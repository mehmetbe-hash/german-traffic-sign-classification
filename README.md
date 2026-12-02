# GTSRB Traffic Sign Classifier

A computer vision capstone project that classifies German traffic signs using a Convolutional Neural Network (CNN) trained on the German Traffic Sign Recognition Benchmark (GTSRB) dataset, deployed as an interactive Streamlit web application.

## Live Demo
- **Streamlit App:** [Launch GTSRB Traffic Sign Classifier](https://german-traffic-sign-classification-nbif3odrgmznbadl4o42gm.streamlit.app)
## Project Structure
- `app.py` — Streamlit web interface for image upload, camera capture, preprocessing, and real-time class/confidence predictions.
- `traffic_sign_cnn_model.keras` — Trained CNN model used for inference.
- `TrafficSignCNN.ipynb` — Notebook covering data preparation, CNN training, and evaluation.
- `requirements.txt` — Python dependencies required to run the app.

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
