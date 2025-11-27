# Fracture Detection ML

This project is a machine learning application for detecting fractures in medical images using deep learning techniques.

## Features

- Image classification for fracture detection
- Web application interface
- Pre-trained models included
- Medical guidance integration

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Gowthamhegde/fracture.git
cd fracture-detection-ml
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Web App
```bash
python app_demo.py
```

### Training the Model
```bash
python src/train_model.py
```

## Project Structure

- `app_demo.py`: Main web application
- `app.py`: Alternative application entry point
- `src/`: Source code directory
  - `model.py`: Model architecture and utilities
  - `train_model.py`: Training script
  - `data_downloader.py`: Data downloading utilities
  - `medical_guidance.py`: Medical guidance features
- `data/`: Dataset directory
- `models/`: Pre-trained models
- `static/`: Static web assets
- `utils/`: Utility scripts

## Models

- `best_model.h5`: Best performing model
- `fracture_model.h5`: Main fracture detection model
- `label_encoder.pkl`: Label encoder for classification

## Requirements

See `requirements.txt` for Python dependencies.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License.
