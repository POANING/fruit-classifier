
## 📸 Dataset

- Dataset: [Fruits 360](https://www.kaggle.com/datasets/moltean/fruits)
- Format: Pre-sorted into `Training` and `Test` directories
- Image size: 100x100 pixels
- Classes: Multiple types of fruits (apple, banana, kiwi, etc.)

## 🧠 Model Overview

The CNN architecture includes:

- Conv2D layers: 3 layers with increasing filters (32, 64, 128)
- MaxPooling2D layers: After each Conv2D
- Dense layers: One hidden dense layer with 128 units
- Output layer: Softmax with `num_classes` units

**Loss Function**: `categorical_crossentropy`  
**Optimizer**: `adam`  
**Metrics**: `accuracy`

## 🛠️ Installation

1. **Clone this repository**
   ```bash
   git clone https://github.com/POANING/Fruits_Classification.git
   cd Fruits_Classification
