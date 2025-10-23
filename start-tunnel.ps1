# --- PowerShell Auto-Setup & Launch Script for StoGen ---
# This script will check for prerequisites, create a virtual environment,
# install dependencies, and launch the Flask app.

$venvDir = ".\.venv"
$venvActivationScript = ".\.venv\Scripts\Activate.ps1"
$requirementsFile = ".\requirements.txt"
$mainScript = ".\main.py"

# Function to stop the script with an error message
function Stop-Script {
    param(
        [string]$ErrorMessage
    )
    Write-Host "`nERROR: $ErrorMessage" -ForegroundColor Red
    Write-Host "The script will now exit." -ForegroundColor Yellow
    pause
    exit 1
}

# --- 1. Check for Python ---
Write-Host "--- 1. Checking for Python ---" -ForegroundColor Green
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Stop-Script "Python is not found in your system PATH. Please install Python 3 (https://www.python.org/downloads/) and ensure it is added to your PATH environment variable."
}
Write-Host "Python found."

# --- 2. Check for core project files ---
Write-Host "`n--- 2. Checking project files ---" -ForegroundColor Green
if (-not (Test-Path $requirementsFile)) {
    Stop-Script "'$requirementsFile' not found. Please make sure the requirements file is in the same directory as this script."
}
Write-Host "'$requirementsFile' found."

if (-not (Test-Path $mainScript)) {
    Stop-Script "'$mainScript' not found. Please make sure the main Python script is in the same directory as this script."
}
Write-Host "'$mainScript' found."

# --- 3. Create Virtual Environment (if needed) ---
Write-Host "`n--- 3. Setting up Virtual Environment ---" -ForegroundColor Green
if (-not (Test-Path $venvDir)) {
    Write-Host "Virtual environment not found. Creating '$venvDir'..." -ForegroundColor Yellow
    python -m venv $venvDir
    if (-not $?) {
        Stop-Script "Failed to create virtual environment."
    }
    Write-Host "Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "Virtual environment found." -ForegroundColor Green
}

# --- 4. Activate the Virtual Environment ---
Write-Host "`n--- 4. Activating virtual environment... ---" -ForegroundColor Green
if (Test-Path $venvActivationScript) {
    # Activate the venv for the current script session
    & $venvActivationScript
    Write-Host "Virtual environment activated."
} else {
    Stop-Script "Could not find activation script at '$venvActivationScript'. The .venv folder might be corrupted. Delete it and run this script again."
}

# --- 5. Install Requirements ---
Write-Host "`n--- 5. Installing/Updating requirements... ---" -ForegroundColor Green
Write-Host "This may take a few minutes, especially for TensorFlow..." -ForegroundColor Cyan
pip.exe install -r $requirementsFile
if (-not $?) {
    Stop-Script "Failed to install requirements from '$requirementsFile'. Please check the file, your internet connection, and ensure you have Microsoft C++ Build Tools installed (required by TensorFlow)."
}
Write-Host "Requirements are up to date." -ForegroundColor Green

# --- 6. Launch the App ---
Write-Host "`n--- 6. Starting Flask Story Generator App ---" -ForegroundColor Green
Write-Host "The app will be available on your local network."
Write-Host "Open http://localhost:5000 or http://<your-local-ip>:5000 in your browser."
Write-Host "Press Ctrl+C in this window to stop the server."

try {
    # Run the Flask app using the Python from the activated venv
    python.exe $mainScript
}
catch {
    Stop-Script "The application crashed with an error: $_"
}

Write-Host "`n--- Server stopped. ---" -ForegroundColor Yellow
pause # Keep the window open after the server stops

