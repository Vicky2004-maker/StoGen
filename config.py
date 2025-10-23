import os

ACTIVE_MODEL = "ollama"

OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "gemma3:4b-it-fp16"

EMBEDDING_MODEL_HANDLE = "vikneshtpk/stogen-embedding/tensorFlow2/v1"
GENERATOR_MODEL_HANDLE = "vikneshtpk/stogen-text-generation/tensorFlow2/v1"

TOKENIZER_FILENAME = 'tokenizer.pkl'
GENERATOR_ARCH_FILENAME = 'generator_model_arch.json'
GENERATOR_WEIGHTS_FILENAME = 'best_generator.weights.h5'
EMBEDDING_ARCH_FILENAME = 'embedding_model_arch.json'

SEQ_LENGTH = 40
