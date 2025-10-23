import pickle
import tensorflow as tf
import os
import kagglehub
from config import (
    EMBEDDING_MODEL_HANDLE,
    GENERATOR_MODEL_HANDLE,
    TOKENIZER_FILENAME,
    GENERATOR_ARCH_FILENAME,
    GENERATOR_WEIGHTS_FILENAME,
    EMBEDDING_ARCH_FILENAME
)


class ModelLoader:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            print("--- Initializing ModelLoader Singleton ---")
            cls._instance = super(ModelLoader, cls).__new__(cls)
            cls._instance._model = None
            cls._instance._tokenizer = None
            cls._instance._device = "Loading..."
            cls._instance._embedding_model_summary = "Not loaded"
            cls._instance._generator_model_summary = "Not loaded"
            cls._instance._load_artifacts()
        return cls._instance

    def _load_artifacts(self):
        print("--- Downloading/locating model artifacts from Kaggle Hub... ---")
        try:
            gpus = tf.config.experimental.list_physical_devices('GPU')
            self._device = "GPU" if gpus else "CPU"
            print(f"Device set to: {self._device}")

            embedding_path = kagglehub.model_download(EMBEDDING_MODEL_HANDLE)
            generator_path = kagglehub.model_download(GENERATOR_MODEL_HANDLE)
            print("Artifacts located successfully.")

            tokenizer_path = os.path.join(embedding_path, TOKENIZER_FILENAME)
            generator_arch_path = os.path.join(generator_path, GENERATOR_ARCH_FILENAME)
            generator_weights_path = os.path.join(generator_path, GENERATOR_WEIGHTS_FILENAME)
            embedding_arch_path = os.path.join(embedding_path, EMBEDDING_ARCH_FILENAME)

            print(f"Loading tokenizer from: {tokenizer_path}")
            with open(tokenizer_path, 'rb') as handle:
                self._tokenizer = pickle.load(handle)
            print("Tokenizer loaded successfully.")

            self._model, self._generator_model_summary = self._load_model_from_json_and_weights(
                generator_arch_path, generator_weights_path
            )
            print("Generator model loaded successfully.")

            _, self._embedding_model_summary = self._load_model_from_json_and_weights(
                embedding_arch_path, None 
            )
            print("Embedding model architecture loaded for summary.")

            print("--- All artifacts loaded. Model is ready. ---")

        except Exception as e:
            print("\n!!! CRITICAL ERROR: Could not load model artifacts. !!!")
            print(f"Error details: {e}\n")
            self._model = None
            self._tokenizer = None
            self._device = "Error"

    def _load_model_from_json_and_weights(self, arch_path, weights_path):
        print(f"Loading model architecture from: {arch_path}")
        with open(arch_path, 'r') as json_file:
            loaded_model_json = json_file.read()

        model = tf.keras.models.model_from_json(loaded_model_json)

        if weights_path:
            print(f"Loading model weights from: {weights_path}")
            model.load_weights(weights_path)

        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        summary_text = "\\n".join(summary_lines)

        return model, summary_text

    def get_model_and_tokenizer(self):
        return self._model, self._tokenizer

    def get_status(self):
        return {
            "model": "Loaded" if self._model else "Error",
            "tokenizer": "Loaded" if self._tokenizer else "Error",
            "device": self._device
        }

    def get_model_summaries(self):
        return {
            "embedding_summary": self._embedding_model_summary,
            "generator_summary": self._generator_model_summary
        }


model_loader_instance = ModelLoader()

