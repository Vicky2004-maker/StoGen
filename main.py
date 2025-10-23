import os
import random
from flask import Flask, render_template, request, Response, stream_with_context, jsonify

from utils.model_loader import model_loader_instance
from utils.generator import generate_text_stream_custom, generate_text_stream_ollama

from config import ACTIVE_MODEL

app = Flask(__name__)

story_starters = [
    "the ambition that had first driven me to such lengths was now a source of unending horror, a sentiment my creation seemed to share",
    "to call it love would be to diminish the tempest that raged between our two houses, a storm that threatened to consume verona itself",
    "the prince learned early that to hold power, a man's conscience must be a servant, not a master",
    "i looked upon my creation, and in its eyes, i saw not a monster, but the lonely reflection of my own damnable soul",
    "my only love sprung from my only hate! too early seen unknown, and known too late!",
]


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/model_info')
def model_info():
    try:
        summaries = model_loader_instance.get_model_summaries()
        return jsonify(summaries)
    except Exception as e:
        return jsonify({
            "embedding_summary": f"Error loading embedding model info: {e}",
            "generator_summary": f"Error loading generator model info: {e}"
        })


@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    prompt = data.get('prompt', '')
    num_words = int(data.get('num_words', 200))
    temperature = float(data.get('temperature', 0.7))

    if ACTIVE_MODEL == 'ollama':
        stream = generate_text_stream_ollama(prompt, temperature, num_words)
    else:
        model, tokenizer = model_loader_instance.get_model_and_tokenizer()
        if model is None or tokenizer is None:
            def error_stream():
                yield "Error: Custom model or tokenizer not loaded. Please check server logs."

            return Response(stream_with_context(error_stream()), mimetype='text/plain')

        stream = generate_text_stream_custom(model, tokenizer, prompt, num_words, temperature)

    return Response(stream_with_context(stream), mimetype='text/plain')


@app.route('/status', methods=['GET'])
def status():
    status_response = model_loader_instance.get_status()
    return jsonify(status_response)


@app.route('/get_starter', methods=['GET'])
def get_starter():
    starter = random.choice(story_starters)
    return jsonify({"starter": starter})


if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_DEBUG', 'True').lower() in ['true', '1', 't']
    app.run(host='0.0.0.0', port=5000, debug=debug_mode)
