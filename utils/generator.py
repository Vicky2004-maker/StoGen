import numpy as np
import re
import ollama
import json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from config import SEQ_LENGTH, OLLAMA_HOST, OLLAMA_MODEL


def generate_text_stream_ollama(prompt, temperature, num_words):
    try:
        client = ollama.Client(host=OLLAMA_HOST)

        system_prompt = f"You are a creative assistant that continues stories based on a user's prompt. Continue the story in a style similar to classic literature. Do not repeat the user's prompt in your response. User only lower letters and do not include professional punctuation. Generate a continuation of about {num_words} words."

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': prompt}
        ]

        response_stream = client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            stream=True,
            options={'temperature': temperature}
        )

        for chunk in response_stream:
            if 'content' in chunk['message']:
                yield chunk['message']['content']

    except Exception as e:
        print(f"Ollama connection error: {e}")
        yield f" Error: Could not connect to Ollama server at {OLLAMA_HOST}. Please ensure Ollama is running and the model '{OLLAMA_MODEL}' is pulled."


def _sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def generate_text_stream_custom(model, tokenizer, seed_text, num_words_to_gen, temperature):
    if not model or not tokenizer:
        yield "Error: Custom model not loaded. "
        return

    reverse_word_index = {v: k for k, v in tokenizer.word_index.items()}
    token_list = tokenizer.texts_to_sequences([seed_text.lower()])[0]

    for _ in range(num_words_to_gen):
        padded_sequence = pad_sequences([token_list], maxlen=SEQ_LENGTH, padding='pre')
        prediction = model.predict(padded_sequence, verbose=0)
        next_index = _sample(prediction[0], temperature)
        output_word = reverse_word_index.get(next_index, '<UNK>')

        if not re.match(r'^[a-zA-Z0-9]', output_word) and output_word != "'":
            yield output_word
        else:
            yield " " + output_word

        token_list.append(next_index)
        if len(token_list) > SEQ_LENGTH:
            token_list = token_list[1:]
