import numpy as np
import os
import tensorflow as tf
import requests
import re
import pickle

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Embedding, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

embedding_size = 128
rnn_size = 512
batch_size = 128
num_epochs = 100
seq_length = 40

dataset_urls = [
    "https://www.gutenberg.org/cache/epub/1513/pg1513.txt",  # Romeo and Juliet
    "https://www.gutenberg.org/cache/epub/84/pg84.txt",  # Frankenstein
    "https://www.gutenberg.org/cache/epub/16328/pg16328.txt",  # The Prince
    # "https://www.gutenberg.org/cache/epub/768/pg768.txt",     # Wuthering Heights
    # "https://www.gutenberg.org/cache/epub/3467/pg3467.txt",   # The Old Man and the Sea
    # "https://www.gutenberg.org/cache/epub/100/pg100.txt",    # The Complete Works of William Shakespeare
    # "https://www.gutenberg.org/cache/epub/37106/pg37106.txt", # The Great Gatsby
    # "https://www.gutenberg.org/cache/epub/67979/pg67979.txt", # The Sun Also Rises
    # "https://www.gutenberg.org/cache/epub/394/pg394.txt",     # The Adventures of Huckleberry Finn
    # "https://www.gutenberg.org/cache/epub/43/pg43.txt"       # The Strange Case of Dr. Jekyll and Mr. Hyde
]

data_dir = 'data_gutenberg'
save_dir = 'save_embeddings'
os.makedirs(data_dir, exist_ok=True)
os.makedirs(save_dir, exist_ok=True)

model_file_checkpoint = os.path.join(save_dir, 'best_embedding_model.keras')
tokenizer_file = os.path.join(save_dir, 'tokenizer.pkl')
embeddings_file = os.path.join(save_dir, 'tuned_word_embeddings.npy')


def download_and_read_books(urls):
    combined_text = ""
    for url in urls:
        filename = os.path.join(data_dir, url.split('/')[-1])
        if not os.path.exists(filename):
            print(f"Downloading {url}...")
            try:
                r = requests.get(url, timeout=20)
                r.raise_for_status()
                with open(filename, 'w', encoding='utf-8-sig') as f:
                    f.write(r.text)
                print(f"Saved to {filename}")
            except requests.exceptions.RequestException as e:
                print(f"Error downloading {url}: {e}")
                continue

        with open(filename, 'r', encoding='utf-8-sig') as f:
            combined_text += f.read() + "\n\n"
    return combined_text


def preprocess_text(text):
    text = re.sub(r'\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK .* \*\*\*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK .* \*\*\*', '', text, flags=re.IGNORECASE)

    text = re.sub(r'^(Chapter|Act|Scene) \w+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[A-Z][A-Z\s]+(?=\.)\.', '', text, flags=re.MULTILINE)

    text = text.lower()

    text = re.sub(r'\s+', ' ', text).strip()

    return text


print("--- Step 1: Loading and Preprocessing Data ---")
full_text = download_and_read_books(dataset_urls)
clean_text = preprocess_text(full_text)
print(f"Total characters in corpus: {len(clean_text)}")

print("Tokenizing text and building vocabulary...")
tokenizer = Tokenizer(oov_token='<UNK>')
tokenizer.fit_on_texts([clean_text])
word_index = tokenizer.word_index
vocab_size = len(word_index) + 1

print(f"Vocabulary size: {vocab_size}")

print("Creating sequences for training...")
input_sequences = []
for line in clean_text.split('.'):
    token_list = tokenizer.texts_to_sequences([line])[0]
    if len(token_list) > 1:
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[:i + 1]
            input_sequences.append(n_gram_sequence)

X = pad_sequences(input_sequences, maxlen=seq_length, padding='pre')
xs, labels = X[:, :-1], X[:, -1]
y = to_categorical(labels, num_classes=vocab_size)

print(f"Shape of training data (X): {xs.shape}")
print(f"Shape of labels (y): {y.shape}")

with open(tokenizer_file, 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print(f"Tokenizer saved to {tokenizer_file}")

print("\n--- Step 2: Building and Training the Model ---")

model = Sequential()
model.add(Embedding(vocab_size, embedding_size, input_length=seq_length - 1))
model.add(Bidirectional(LSTM(rnn_size)))
model.add(Dropout(0.5))
model.add(Dense(vocab_size, activation='softmax'))

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

checkpoint = ModelCheckpoint(model_file_checkpoint, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
early_stopping = EarlyStopping(monitor='val_accuracy', patience=5, verbose=1, mode='max')

model.summary()

history = model.fit(
    xs, y,
    epochs=num_epochs,
    batch_size=batch_size,
    validation_split=0.1,
    callbacks=[checkpoint, early_stopping],
    verbose=1
)

print("\n--- Step 3: Extracting and Using the Tuned Word Embeddings ---")
best_model = load_model(model_file_checkpoint)

trained_embeddings = best_model.layers[0].get_weights()[0]
print(f"Shape of the trained embedding matrix: {trained_embeddings.shape}")

np.save(embeddings_file, trained_embeddings)
print(f"Tuned embeddings saved to {embeddings_file}")


def get_word_vector(word, tokenizer, embeddings):
    word = word.lower()
    if word not in tokenizer.word_index:
        print(f"'{word}' is not in the vocabulary.")
        return None
    word_id = tokenizer.word_index[word]
    vector = embeddings[word_id]
    return vector


print("\n--- Embedding Vector Demonstration ---")
vector_king = get_word_vector("king", tokenizer, trained_embeddings)
if vector_king is not None:
    print(f"Vector for 'king': {vector_king[:10]}... (first 10 of {embedding_size} dimensions)")

vector_queen = get_word_vector("queen", tokenizer, trained_embeddings)
if vector_queen is not None:
    print(f"Vector for 'queen': {vector_queen[:10]}... (first 10 of {embedding_size} dimensions)")

vector_love = get_word_vector("love", tokenizer, trained_embeddings)
if vector_love is not None:
    print(f"Vector for 'love': {vector_love[:10]}... (first 10 of {embedding_size} dimensions)")
