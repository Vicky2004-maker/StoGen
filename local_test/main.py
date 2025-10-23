# ==============================================================================
# Simple Kaggle Inference Script
# FINAL VERSION: Loads models from Kaggle Hub and uses a robust word_index.json
# to reconstruct the tokenizer, permanently fixing loading errors.
# ==============================================================================

import numpy as np
import os
import tensorflow as tf
import json
import re
import kagglehub
import random
import sys

from tensorflow.keras.models import model_from_json
from tensorflow.keras.preprocessing.text import Tokenizer  # We create a new tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

print(f"TensorFlow Version: {tf.__version__}")

# ==============================================================================
# 1. Verify GPU Availability and Define Paths
# ==============================================================================
print("\n--- Verifying GPU and Defining Paths ---")

# GPU setup
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.experimental.list_logical_devices('GPU')
        print(f"{len(gpus)} Physical GPUs, {len(logical_gpus)} Logical GPUs found.")
        gpu_device_name = '/GPU:0'
    except RuntimeError as e:
        print(e)
        gpu_device_name = '/CPU:0'
else:
    print("No GPU found, will run on CPU.")
    gpu_device_name = '/CPU:0'

# --- Kaggle Hub Model Handles ---
EMBEDDING_MODEL_HANDLE = "vikneshtpk/stogen-embedding/tensorFlow2/v1"
GENERATOR_MODEL_HANDLE = "vikneshtpk/stogen-text-generation/tensorFlow2/v1"

# --- Generation Parameters ---
SEQ_LENGTH = 40
WORDS_TO_GENERATE = 200
TEMPERATURE = 0.7

# --- Tuned Story Starters ---
story_starters = [
    "The ambition that had first driven me to such lengths was now a source of unending horror, a sentiment my creation seemed to share.",
    "To call it love would be to diminish the tempest that raged between our two houses, a storm that threatened to consume Verona itself.",
    "The prince learned early that to hold power, a man's conscience must be a servant, not a master."
]
seed_text_raw = random.choice(story_starters)

# ==============================================================================
# 2. Load Model and Tokenizer within GPU context
# ==============================================================================
print(f"\n--- Loading artifacts and placing model on {gpu_device_name} ---")

try:
    with tf.device(gpu_device_name):
        print("Downloading/locating model artifacts from Kaggle Hub...")
        embedding_path = kagglehub.model_download(EMBEDDING_MODEL_HANDLE)
        generator_path = kagglehub.model_download(GENERATOR_MODEL_HANDLE)
        print("Artifacts located successfully.")

        # --- UPDATED: Load Tokenizer from word_index.json ---
        word_index_path = os.path.join(embedding_path, 'word_index.json')
        print(f"Loading word_index from: {word_index_path}")
        with open(word_index_path, 'r', encoding='utf-8') as f:
            word_index = json.load(f)

        # Manually reconstruct the tokenizer
        tokenizer = Tokenizer(oov_token='<UNK>')
        tokenizer.word_index = word_index
        print("Tokenizer reconstructed successfully from word_index.json.")

        # --- Load Generator Model from JSON and H5 ---
        generator_arch_path = os.path.join(generator_path, 'generator_model_arch.json')
        generator_weights_path = os.path.join(generator_path, 'best_generator.weights.h5')

        print(f"Loading model architecture from: {generator_arch_path}")
        with open(generator_arch_path, 'r') as json_file:
            loaded_model_json = json_file.read()
        final_model = model_from_json(loaded_model_json)
        print("Model architecture loaded.")

        print(f"Loading model weights from: {generator_weights_path}")
        final_model.load_weights(generator_weights_path)
        print("Model weights loaded.")

    print("\n--- Model is ready for generation on the designated device ---")

except Exception as e:
    print(f"\n!!! CRITICAL ERROR: Could not load artifacts. !!!")
    print(f"Error details: {e}")
    raise


# ==============================================================================
# 3. Text Generation Logic
# ==============================================================================

def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


token_list = tokenizer.texts_to_sequences([seed_text_raw.lower()])[0]
padded_seed = pad_sequences([token_list], maxlen=SEQ_LENGTH, padding='pre')
generated_text = seed_text_raw

# Create the reverse mapping from the loaded tokenizer
reverse_word_index = {v: k for k, v in tokenizer.word_index.items()}

print(f'\nGenerating text with seed: "{seed_text_raw}"\n')

with tf.device(gpu_device_name):
    for _ in range(WORDS_TO_GENERATE):
        seed_tensor = tf.convert_to_tensor(padded_seed, dtype=tf.int32)
        prediction = final_model(seed_tensor, training=False)
        prediction_np = prediction.numpy()

        next_index = sample(prediction_np[0], temperature=TEMPERATURE)
        output_word = reverse_word_index.get(next_index, '<UNK>')

        if output_word == '<UNK>':
            continue

        if not re.match(r'^[a-zA-Z0-9]', output_word) and output_word not in ["'"]:
            generated_text += output_word
        else:
            generated_text += " " + output_word

        token_list.append(next_index)
        if len(token_list) > SEQ_LENGTH:
            token_list = token_list[1:]
        padded_seed = pad_sequences([token_list], maxlen=SEQ_LENGTH, padding='pre')

# ==============================================================================
# 4. Print the Final Output
# ==============================================================================
print("--- Generated Text ---")
print(generated_text)

