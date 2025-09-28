# OCR Error Detection Service

This service provides a web interface to upload images and detect error messages using Tesseract OCR. It is designed to be packaged as a standalone application that can run on a Windows machine without an internet connection or pre-installed dependencies.

## How to Run the Packaged Service

These instructions are for running the application on a target offline machine.

1.  **Transfer the Application:**
    *   Copy the entire application folder (e.g., `ocr_service`) to the target machine.

2.  **Start the Service:**
    *   Navigate into the application folder and double-click `ocr_service.exe`.
    *   A command prompt window will appear, indicating that the web server is running. Do not close this window.

3.  **Access the Service:**
    *   Open a web browser on the same machine.
    *   Go to the following address: `http://127.0.0.1:5000`

## How to Build from Source

These instructions are for developers who want to build the application from the source code. This process requires an internet connection.

### Prerequisites

*   Python 3.9+
*   An internet connection (for downloading dependencies).

### Build Steps

1.  **Set Up the Environment:**
    *   Open a command prompt in the project's root directory.
    *   Create and activate a Python virtual environment:
        ```bash
        python -m venv .venv
        .venv\Scripts\activate
        ```

2.  **Install Dependencies:**
    *   Install all required Python packages:
        ```bash
        pip install -r requirements.txt
        ```

3.  **Build the Executable:**
    *   Run the PyInstaller command to package the application:
        ```bash
        python -m PyInstaller --name ocr_service --add-data "templates;templates" --clean main.py
        ```
    *   This creates a `dist/ocr_service` directory containing the application executable and its Python dependencies.

4.  **Bundle Tesseract OCR for Offline Use:**
    *   **Download Tesseract:** On a machine with internet, download the Tesseract OCR installer for Windows. A trusted source is the [Tesseract at UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) project.
    *   **Install Tesseract:** Run the installer and note the installation path (e.g., `C:\Program Files\Tesseract-OCR`).
    *   **Copy Tesseract into the Build:**
        1.  Copy the entire `Tesseract-OCR` folder from its installation location.
        2.  Paste it into the build output directory: `dist/ocr_service/`.
        3.  **Crucially, rename the pasted folder** from `Tesseract-OCR` to `tesseract`.

After these steps, the `dist/ocr_service` folder is a complete, self-contained application ready to be transferred and run anywhere.
