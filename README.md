-----

# StoGen: A Bi-LSTM Story Generator

A comprehensive technical breakdown of the full-stack web application.

-----

## Table of Contents

1.  [Project Overview](#1-project-overview)
2.  [Application Interface & Features](#2-application-interface--features)
3.  [Quick Start (How to Run)](#3-quick-start-how-to-run)
4.  [Project Structure](#4-project-structure)
5.  [Core Backend: Flask & ML (Detailed)](#5-core-backend-flask--ml-detailed)
      * [5.1. `main.py`: The Web Server](#51-mainpy-the-web-server)
      * [5.2. `model_loader.py`: The Model Singleton](#52-modelloaderpy-the-model-singleton)
      * [5.3. `generator.py`: The Text Generation Engine](#53-generatorpy-the-text-generation-engine)
      * [5.4. `config.py`: The Configuration](#54-configpy-the-configuration)
6.  [Core Frontend: HTML & JS (Detailed)](#6-core-frontend-html--js-detailed)
      * [6.1. `index.html`: The Main UI](#61-indexhtml-the-main-ui)
      * [6.2. `script.js`: The Client-Side Logic](#62-scriptjs-the-client-side-logic)
      * [6.3. `about.html`: The Project Deep-Dive](#63-abouthtml-the-project-deep-dive)
      * [6.4. `style.css`: The Theming](#64-stylecss-the-theming)

-----

## 1\. Project Overview

**StoGen** is a full-stack web application that allows users to generate creative text in real-time. It is powered by a custom-trained Bidirectional Long Short-Term Memory (Bi-LSTM) network, which learned to write in a classic literary style from a corpus of Project Gutenberg texts.

The application features a streaming chat interface where a user provides a prompt, and the server streams the generated text back one word at a time, creating a "live typing" effect. The entire system is built with a Python/Flask backend and a vanilla HTML, CSS, and JavaScript frontend.

### Core Technology Stack

  * **Backend:** Flask (Python)
  * **Machine Learning:** TensorFlow, Keras
  * **Model Hosting:** Kaggle Hub
  * **Frontend:** HTML5, CSS3, JavaScript (ES6+)

-----

## 2\. Application Interface & Features

The main interface (`index.html`) is split into two primary components: the Chat Window and the System Dashboard.

### A. The Chat Window

This is the main interaction area for the user.

  * **Chat Header:** Displays the project title ("StoGen") and a subtitle.
  * **Message Area:** This panel displays the conversation. User messages appear on the right, and the bot's generated responses appear on the left.
  * **Input Form:** A sleek, rounded input form at the bottom containing:
      * **Text Input:** Where the user types their story prompt (e.g., "The old house stood on a hill...").
      * **Random Starter Button:** (Icon: concentric circles) Fetches a random, pre-defined story starter from the backend (`/get_starter`) to help with writer's block.
      * **Send Button:** (Icon: paper plane) Submits the prompt to the backend to begin generation.

### B. The System Dashboard

This sidebar provides real-time status updates on the backend and allows the user to control the generation parameters.

  * **System Status:**
      * **Generator Model:** Shows `Pending...`, then `Loaded` or `Error`.
      * **Tokenizer:** Shows `Pending...`, then `Loaded` or `Error`.
      * **Device:** Shows `Pending...`, then `GPU` or `CPU`, indicating the hardware used for inference.
  * **Generation Settings:**
      * **Creativity (Temperature):** A slider (0.1 to 1.5) that controls the randomness of the model's predictions. Lower values (e.g., 0.5) produce more predictable text, while higher values (e.g., 1.0) produce more surprising or "creative" text.
      * **Max Words to Generate:** A slider (50 to 500) that controls the maximum length of the bot's response.
  * **About Link:** A link to the `about.html` page, which details the model architecture.

-----

## 3\. Quick Start (How to Run)

Follow these steps to run the application on your local machine. The provided `start_tunnel.ps1` script automates this process on Windows.

### Prerequisites

  * **Python 3.8+** and `pip` installed and added to your system's PATH.
  * An internet connection (to download models from Kaggle Hub and install dependencies).

### Step-by-Step Instructions

1.  **Get the Code:**
    Download and unzip the project folder or clone it using Git:

    ```bash
    git clone <your-repo-url>
    cd StoGen
    ```

2.  **Create a Virtual Environment:**
    It's highly recommended to create a virtual environment to manage dependencies.

    ```bash
    python -m venv .venv
    ```

3.  **Activate the Environment:**
    On Windows (PowerShell):

    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```

    On macOS/Linux:

    ```bash
    source .venv/bin/activate
    ```

4.  **Install Dependencies:**
    Install all required Python packages from the `requirements.txt` file.

    ```bash
    pip install -r requirements.txt
    ```

    This will install `tensorflow`, `keras`, `kagglehub`, and `flask`.

5.  **Run the Application:**
    Start the Flask server.

    ```bash
    python main.py
    ```

    The server will start, and the console will show the models being downloaded from Kaggle Hub and loaded into memory.

6.  **Access the App:**
    Once the server is running (it will say "Running on [http://0.0.0.0:5000/](http://0.0.0.0:5000/)"), open your web browser and go to:

    ```
    http://localhost:5000
    ```

-----

## 4\. Project Structure

```text
StoGen/
├── .venv/                   # Virtual environment (ignored)
├── static/                  # Frontend assets
│   ├── css/
│   │   └── style.css        # Main stylesheet
│   └── js/
│       └── script.js        # Main JavaScript file
├── templates/               # Flask HTML templates
│   ├── about.html           # "About" page
│   └── index.html           # Main chat interface
├── utils/                   # Backend Python modules
│   ├── generator.py         # Text generation logic
│   └── model_loader.py      # Model loading singleton
├── config.py                # Configuration variables
├── main.py                  # Main Flask server file
├── requirements.txt         # Python dependencies
└── start_tunnel.ps1       # Windows setup & launch script
```

-----

## 5\. Core Backend: Flask & ML (Detailed)

The backend is responsible for serving the web pages, loading the ML models, and handling the real-time text generation.

### 5.1. `main.py`: The Web Server

This is the entry point of the application, built with Flask. It defines all API endpoints (routes).

  * **`@app.route('/')`**: Serves the main chat page, `index.html`.
  * **`@app.route('/about')`**: Serves the `about.html` page.
  * **`@app.route('/model_info')`**: An API endpoint that returns a JSON object with the model architecture summaries (loaded by `model_loader.py`). This is fetched by `about.html`.
  * **`@app.route('/generate', methods=['POST'])`**: The core generation endpoint.
    1.  It receives a JSON payload with `prompt`, `num_words`, and `temperature`.
    2.  It gets the loaded model and tokenizer from the `model_loader_instance`.
    3.  It calls `generate_text_stream()` from `generator.py`.
    4.  It returns the output as a `Response` with `stream_with_context`, which streams the text word-by-word back to the client.
  * **`@app.route('/status', methods=['GET'])`**: An API endpoint that returns the status of the model, tokenizer, and device from the `model_loader_instance`. This is fetched by `script.js` on page load.
  * **`@app.route('/get_starter', methods=['GET'])`**: An API endpoint that simply picks a random string from the `story_starters` list and returns it as JSON.

### 5.2. `model_loader.py`: The Model Singleton

This clever module ensures the large ML models are loaded only **once** when the server starts, not on every request.

  * **Singleton Pattern:** It uses the `__new__` method to create a single instance of the `ModelLoader` class. The first time `model_loader_instance` is imported, it initializes. Every subsequent import gets the *same* instance.
  * **`_load_artifacts()`**: This is the main loading function.
    1.  Detects if a `GPU` is available via `tf.config.experimental.list_physical_devices('GPU')`.
    2.  Uses `kagglehub.model_download()` to fetch the model handles specified in `config.py`. This automatically downloads and caches the model files.
    3.  Loads the `tokenizer.pkl` file using `pickle`.
    4.  Calls `_load_model_from_json_and_weights()` to load the generator model's architecture (from `.json`) and then its weights (from `.weights.h5`).
    5.  It also loads the embedding model's architecture (for the 'About' page) and stores all model summaries as strings.
  * **Public Methods:**
      * `get_model_and_tokenizer()`: Returns the loaded model and tokenizer objects to `main.py`.
      * `get_status()`: Returns the status dictionary (e.g., `{"model": "Loaded", ...}`).
      * `get_model_summaries()`: Returns the architecture summaries for the 'About' page.

### 5.3. `generator.py`: The Text Generation Engine

This file contains the core logic for predicting text word-by-word.

  * **`generate_text_stream(...)`**: This is a [Python generator function](https://realpython.com/introduction-to-python-generators/) (it uses `yield`).
    1.  It converts the `seed_text` (prompt) into a sequence of numbers (tokens) using the `tokenizer`.
    2.  It loops `num_words_to_gen` times. In each loop:
    3.  It pads the current token sequence to match the model's required input length (`SEQ_LENGTH = 40`) using `pad_sequences`.
    4.  It feeds this padded sequence to `model.predict()`.
    5.  The model outputs a probability distribution (logits) for every word in the vocabulary.
    6.  This distribution is passed to `_sample()` to pick the *next* word.
    7.  The chosen word (an index) is converted back to a string (e.g., "house").
    8.  It `yield`s this word (with a preceding space for formatting), sending it immediately to the client.
    9.  The new word's token is appended to the token list, and the list is trimmed to maintain the sequence length for the next prediction.
  * **`_sample(preds, temperature)`**: This crucial function controls creativity.
    1.  It takes the raw model predictions (`preds`).
    2.  It applies a logarithmic and temperature-scaling formula: Maintains the original `SEQ_LENGTH` for compatibility with the pre-trained model.
    3.  This re-weights the probabilities. A low temperature makes high-probability words *even more* likely, leading to safe, predictable text. A high temperature flattens the distribution, giving "weirder" or less common words a higher chance of being picked.
    4.  It uses `np.random.multinomial()` to randomly pick a word based on these new, scaled probabilities.

### 5.4. `config.py`: The Configuration

A simple file to store global constants, making them easy to change.

  * `EMBEDDING_MODEL_HANDLE`: The Kaggle Hub path for the embedding model.
  * `GENERATOR_MODEL_HANDLE`: The Kaggle Hub path for the main generator model.
  * `TOKENIZER_FILENAME`, `GENERATOR_ARCH_FILENAME`, etc.: The specific filenames for the artifacts within the Kaggle Hub models.
  * `SEQ_LENGTH`: A critical hyperparameter. It defines that the model looks at the previous **40 words** to predict the next one.

-----

## 6\. Core Frontend: HTML & JS (Detailed)

The frontend is built with vanilla HTML, CSS, and JavaScript, demonstrating a modern web interface without a heavy framework.

### 6.1. `index.html`: The Main UI

This file defines the HTML structure (the DOM) for the main application page. It links to `style.css` and `script.js`. Its layout is defined by the `div` elements for `main-container`, `chat-window`, and `status-dashboard`. All interactive elements (buttons, inputs, sliders) have unique `id` attributes so `script.js` can control them.

### 6.2. `script.js`: The Client-Side Logic

This is the brain of the frontend, handling all user interactions and communication with the backend.

  * **DOM Content Loaded:** All code is wrapped in a `DOMContentLoaded` listener to ensure the HTML is fully loaded before the script runs.
  * **Element Selection:** It starts by getting references to all important HTML elements (the form, input, buttons, sliders, etc.).
  * **Slider Listeners:** It attaches `input` event listeners to the sliders to update the `<span>` tags with the current `temperature-value` and `words-value`.
  * **`fetchStatus()`**: An `async` function that runs on page load. It calls the `/status` endpoint, gets the JSON response, and calls `updateStatusIndicator()` to change the dashboard's text and color (e.g., from "Pending..." to "Loaded" with a green background).
  * **Random Starter Button:** An `async` `click` listener that calls the `/get_starter` endpoint and sets the `messageInput.value` to the returned starter text.
  * **Form Submit Listener:** The most important part.
    1.  It prevents the default form submission (which would reload the page).
    2.  It gets the `prompt`, `temperature`, and `num_words` from the UI.
    3.  It calls `addMessage()` to immediately display the user's prompt in the chat.
    4.  It calls `createBotMessage()`, which creates the bot's message bubble (with the prompt in a faint color) and a blinking cursor `<span>`.
    5.  It uses the `fetch()` API to make a `POST` request to `/generate` with the JSON payload.
    6.  **The Streaming Logic:** This is the key. Instead of waiting for the full response, it gets the `response.body.getReader()`.
          * It uses a `while (true)` loop to read chunks of data from the stream.
          * A `TextDecoder` converts the binary chunks (`value`) into a text string.
          * This text string (which is one or more words) is appended directly to the `generatedTextElement.textContent`.
          * This loop continues until the stream is `done`, at which point it breaks.
    7.  **Finally Block:** It removes the blinking cursor and re-enables the input form, even if an error occurred.

### 6.3. `about.html`: The Project Deep-Dive

This is a static HTML page with one piece of dynamic content. It explains the project's background, including the two-stage training process (Stage 1: Embedding Model, Stage 2: Text Generation Model).

  * **Dynamic Content:** It contains a small `<script>` tag that runs on page load.
  * This script fetches from the `/model_info` endpoint.
  * It then populates the `<pre>` tags (`#embedding-arch` and `#generator-arch`) with the model summary text returned from the server. This allows the README to show the *actual* model architectures being used by the backend.

### 6.4. `style.css`: The Theming

This file handles all the visual styling. It uses modern CSS practices.

  * **CSS Variables (`:root`):** Defines a color palette for the dark mode theme (e.g., `--bg-dark`, `--surface-1`, `--primary`). This makes it easy to change the site's entire look from one place.
  * **Selectors:** Uses a combination of element, class (e.g., `.message-bubble`, `.user-message`), and ID selectors to style every component.
  * **Flexbox:** Used extensively to create the main page layout (`.main-container`) and align items within components (like the input form).
  * **Blinking Cursor:** A simple `@keyframes blink` animation is defined to make the bot's cursor pulse.