import numpy as np
import os
import tensorflow as tf
import requests
import re
import pickle

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Embedding, Dropout, BatchNormalization, Activation
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam  # <--- CORRECTED: Added the missing import

embedding_size = 128
rnn_size = 512
batch_size = 128
seq_length = 40
num_epochs_generator = 100
vocab_size_cap = 20000

dataset_urls = [
    "https://www.gutenberg.org/cache/epub/1513/pg1513.txt", "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    "https://www.gutenberg.org/cache/epub/16328/pg16328.txt", "https://www.gutenberg.org/cache/epub/768/pg768.txt",
    # "https://www.gutenberg.org/cache/epub/3467/pg3467.txt", "https://www.gutenberg.org/cache/epub/100/pg100.txt",
    # "https://www.gutenberg.org/cache/epub/37106/pg37106.txt", "https://www.gutenberg.org/cache/epub/67979/pg67979.txt",
    # "https://www.gutenberg.org/cache/epub/394/pg394.txt", "https://www.gutenberg.org/cache/epub/43/pg43.txt"
]

data_dir = 'data_gutenberg_full'
embedding_save_dir = 'save_embeddings'
generator_save_dir = 'save_generator'

os.makedirs(data_dir, exist_ok=True)
os.makedirs(generator_save_dir, exist_ok=True)

tokenizer_file = os.path.join(embedding_save_dir, 'tokenizer.pkl')
embeddings_file = os.path.join(embedding_save_dir, 'tuned_word_embeddings.npy')

generator_model_file = os.path.join(generator_save_dir, 'best_generator_model.keras')


def load_data_and_create_sequences(tokenizer_path):
    print("--- Starting Data Preparation ---")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(
            f"Tokenizer file not found at {tokenizer_path}. Please run the embedding generator first.")

    with open(tokenizer_path, 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("Pre-trained tokenizer loaded successfully.")

    combined_text = ""
    for url in dataset_urls:
        filename = os.path.join(data_dir, url.split('/')[-1])
        if not os.path.exists(filename):
            print(f"Downloading {url}...")
            r = requests.get(url)
            with open(filename, 'w', encoding='utf-8-sig') as f:
                f.write(r.text)
        with open(filename, 'r', encoding='utf-8-sig') as f:
            text = f.read()
            start_marker = re.search(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK .* \*\*\*", text)
            end_marker = re.search(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK .* \*\*\*", text)
            start_index = start_marker.end() if start_marker else 0
            end_index = end_marker.start() if end_marker else -1
            combined_text += text[start_index:end_index]

    clean_text = re.sub(r'\s+', ' ', combined_text.lower()).strip()

    input_sequences = []
    for line in clean_text.split('.'):
        token_list = tokenizer.texts_to_sequences([line])[0]
        if len(token_list) > 1:
            for i in range(1, len(token_list)):
                n_gram_sequence = token_list[:i + 1]
                input_sequences.append(n_gram_sequence)

    X = pad_sequences(input_sequences, maxlen=seq_length + 1, padding='pre')
    xs, labels = X[:, :-1], X[:, -1]
    vocab_size = min(len(tokenizer.word_index) + 1, vocab_size_cap)
    y = to_categorical(labels, num_classes=vocab_size)

    return xs, y, tokenizer, vocab_size


xs, y, tokenizer, vocab_size = load_data_and_create_sequences(tokenizer_file)

print("\n--- STAGE 2: Training the Text Generation Model ---")


def build_generator_model(vocab_size, embedding_size, rnn_size, seq_length, embedding_matrix):
    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_size,
            weights=[embedding_matrix],
            input_length=seq_length,
            trainable=False
        ),
        Bidirectional(LSTM(rnn_size, return_sequences=True)),
        BatchNormalization(),
        Bidirectional(LSTM(rnn_size)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(vocab_size, activation='softmax')
    ])
    optimizer = Adam(learning_rate=0.0005, clipnorm=1.0)
    model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    return model


if not os.path.exists(embeddings_file):
    raise FileNotFoundError(
        f"Embeddings file not found at {embeddings_file}. Please run the embedding generator first.")
embedding_matrix = np.load(embeddings_file)
print("Pre-trained embedding matrix loaded successfully.")

if vocab_size != embedding_matrix.shape[0]:
    print(
        f"Warning: Vocabulary size mismatch. Tokenizer has {vocab_size} words, but embedding matrix has {embedding_matrix.shape[0]}. Truncating/Padding embedding matrix.")
    new_embedding_matrix = np.zeros((vocab_size, embedding_size))
    min_size = min(vocab_size, embedding_matrix.shape[0])
    new_embedding_matrix[:min_size, :] = embedding_matrix[:min_size, :]
    embedding_matrix = new_embedding_matrix

generator_model = build_generator_model(vocab_size, embedding_size, rnn_size, seq_length, embedding_matrix)
generator_model.summary()

callbacks_gen = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint(generator_model_file, monitor='val_loss', save_best_only=True, mode='min', verbose=1)
]

generator_model.fit(
    xs, y,
    epochs=num_epochs_generator,
    batch_size=batch_size,
    validation_split=0.1,
    callbacks=callbacks_gen
)

print("\n--- Final Text Generation ---")
final_model = load_model(generator_model_file)
word_index = tokenizer.word_index
reverse_word_index = {v: k for k, v in word_index.items()}


def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


seed_text_raw = "he was a man of great courage and fortitude"
token_list = tokenizer.texts_to_sequences([seed_text_raw])[0]
padded_seed = pad_sequences([token_list], maxlen=seq_length, padding='pre')
generated_text = seed_text_raw

print(f'Generating text with seed: "{seed_text_raw}"\n')

for _ in range(200):
    prediction = final_model.predict(padded_seed, verbose=0)
    next_index = sample(prediction[0])
    output_word = reverse_word_index.get(next_index, '<UNK>')

    if not re.match(r'^[a-zA-Z0-9]', output_word) and output_word not in ["'"]:
        generated_text += output_word
    else:
        generated_text += " " + output_word

    token_list.append(next_index)
    padded_seed = pad_sequences([token_list], maxlen=seq_length, padding='pre')

print("--- Generated Text ---")
print(generated_text)
