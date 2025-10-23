document.addEventListener('DOMContentLoaded', () => {
    const messageForm = document.getElementById('message-form');
    const messageInput = document.getElementById('message-input');
    const sendButton = document.getElementById('send-button');
    const chatMessages = document.getElementById('chat-messages');
    const randomStarterBtn = document.getElementById('random-starter-btn');

    const tempSlider = document.getElementById('temperature-slider');
    const tempValue = document.getElementById('temperature-value');
    const wordsSlider = document.getElementById('words-slider');
    const wordsValue = document.getElementById('words-value');

    tempSlider.addEventListener('input', () => {
        tempValue.textContent = parseFloat(tempSlider.value).toFixed(2);
    });
    wordsSlider.addEventListener('input', () => {
        wordsValue.textContent = wordsSlider.value;
    });

    fetchStatus();

    randomStarterBtn.addEventListener('click', async () => {
        try {
            setLoadingState(true);
            const response = await fetch('/get_starter');
            const data = await response.json();
            messageInput.value = data.starter;
            messageInput.focus();
        } catch (error) {
            console.error('Error fetching random starter:', error);
            messageInput.placeholder = 'Could not fetch starter...';
        } finally {
            setLoadingState(false);
        }
    });

    messageForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const prompt = messageInput.value.trim();
        if (!prompt) return;

        setLoadingState(true);

        addMessage(prompt, 'user-message');
        messageInput.value = '';

        const botMessageElement = createBotMessage(prompt);
        const generatedTextElement = botMessageElement.querySelector('.generated-text');
        const cursorElement = botMessageElement.querySelector('.cursor');

        try {
            const response = await fetch('/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: prompt,
                    temperature: parseFloat(tempSlider.value),
                    num_words: parseInt(wordsSlider.value, 10)
                }),
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;

                const chunk = decoder.decode(value, { stream: true });
                generatedTextElement.textContent += chunk;
                chatMessages.scrollTop = chatMessages.scrollHeight;
            }

        } catch (error) {
            console.error('Error during text generation:', error);
            generatedTextElement.textContent = 'Sorry, an error occurred. Please check the server logs.';
            generatedTextElement.style.color = '#CF6679';
        } finally {
            cursorElement.remove();
            setLoadingState(false);
        }
    });

    function addMessage(text, className) {
        const messageBubble = document.createElement('div');
        messageBubble.className = `message-bubble ${className}`;
        messageBubble.textContent = text;
        chatMessages.appendChild(messageBubble);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return messageBubble;
    }

    function createBotMessage(promptText) {
        const messageBubble = document.createElement('div');
        messageBubble.className = 'message-bubble bot-message';

        const promptSpan = document.createElement('span');
        promptSpan.className = 'prompt-text';
        promptSpan.textContent = promptText;

        const generatedSpan = document.createElement('span');
        generatedSpan.className = 'generated-text';

        const cursorSpan = document.createElement('span');
        cursorSpan.className = 'cursor';

        messageBubble.appendChild(promptSpan);
        messageBubble.appendChild(generatedSpan);
        messageBubble.appendChild(cursorSpan);

        chatMessages.appendChild(messageBubble);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return messageBubble;
    }

    function setLoadingState(isLoading) {
        messageInput.disabled = isLoading;
        sendButton.disabled = isLoading;
        randomStarterBtn.disabled = isLoading;
        if (isLoading) {
            messageInput.placeholder = 'Please wait...';
        } else {
            messageInput.placeholder = 'Start writing a story...';
            messageInput.focus();
        }
    }

    async function fetchStatus() {
        try {
            const response = await fetch('/status');
            const data = await response.json();

            updateStatusIndicator('model-status', data.model);
            updateStatusIndicator('tokenizer-status', data.tokenizer);
            updateStatusIndicator('device-status', data.device);

        } catch (error) {
            console.error('Error fetching status:', error);
            updateStatusIndicator('model-status', 'Error');
            updateStatusIndicator('tokenizer-status', 'Error');
            updateStatusIndicator('device-status', 'Error');
        }
    }

    function updateStatusIndicator(elementId, status) {
        const indicator = document.getElementById(elementId);
        if (indicator) {
            indicator.textContent = status;
            indicator.className = 'status-indicator';
            if (status.toLowerCase() === 'loaded' || status.toLowerCase() === 'gpu' || status.toLowerCase() === 'cpu') {
                indicator.classList.add('loaded');
            } else if (status.toLowerCase() === 'error') {
                indicator.classList.add('error');
            }
        }
    }
});

