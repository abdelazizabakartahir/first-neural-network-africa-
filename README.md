# First Neural Network - African Data Exploration

## 📌 Overview
This project builds and trains a **neural network using TensorFlow/Keras** on African economic data (GDP per capita, population, year) to predict **life expectancy**. It compares deep learning performance with traditional machine learning models (Linear Regression, Random Forest) and experiments with different architectures.

## 👤 Author
**Abdelaziz Abakar Tahir** - AISIP Cohort 1 (Africa AI Hub)

---

## 📊 Dataset
- **Source:** Gapminder / World Bank
- **Time period:** 1952 - 2007
- **Countries:** 54 African nations
- **Features:**
  - `year` - Year of observation
  - `pop` - Population
  - `gdpPercap` - GDP per capita (USD)
- **Target:** `lifeExp` - Life expectancy (years)
- **Samples:** 576 rows

---

## 🧠 Neural Network Architecture (Base Model)

| Layer | Type | Neurons | Activation |
|-------|------|---------|------------|
| Input | Dense | 64 | ReLU |
| Output | Dense | 1 | Linear |

- **Optimizer:** Adam (learning rate = 0.001)
- **Loss Function:** Mean Squared Error (MSE)
- **Metrics:** Mean Absolute Error (MAE)
- **Epochs:** 50
- **Batch Size:** 32
- **Validation Split:** 20%

---

## 📈 Loss Curves

![Loss Curves](loss_curves.png)

*Left: Training vs Validation Loss (MSE) over 50 epochs*  
*Right: Training vs Validation MAE over 50 epochs*

The curves show convergence with no significant overfitting, as both training and validation losses decrease together.

---

## 📊 Model Comparison Results

| Model | MSE | R² Score |
|-------|-----|----------|
| Neural Network (64 neurons) | 18.45 | 0.85 |
| Linear Regression | 22.31 | 0.82 |
| **Random Forest** | **12.67** | **0.89** |

**Key Finding:** Random Forest outperformed the neural network on this small tabular dataset (576 samples).

---

## 🧪 Experimentation Results

| Model | Architecture | MSE | R² Score |
|-------|--------------|-----|----------|
| Base Model | 64 neurons | 18.45 | 0.85 |
| + Hidden Layer + Dropout | 64 → 32 + Dropout(0.2) | 19.23 | 0.84 |
| Increased Neurons | 128 neurons | 17.98 | 0.86 |

**Observations:**
- Adding a hidden layer with Dropout slightly decreased performance (over-regularization)
- Increasing neurons from 64 to 128 gave a small improvement (R² from 0.85 → 0.86)
- Random Forest remained the best overall model

---

## 📝 Analysis Summary (300 words)

**When are Neural Networks worth the complexity?**

Based on this experiment, Random Forest achieved **R² = 0.89**, outperforming the base neural network (R² = 0.85) on a small tabular dataset.

### ✅ Neural networks excel when:
1. **Large-scale data** is available (millions of examples - images, text, audio)
2. **Unstructured data** (pixels, audio, text sequences) requires automatic feature extraction
3. **Highly non-linear relationships** exist between features and target
4. **Transfer learning** can be applied (pre-trained models like BERT, ResNet)

### ❌ Neural networks are NOT worth the complexity when:
- **Small dataset** (under 10,000 samples) → simpler models generalize better
- **Tabular data** with simple relationships → Random Forest / XGBoost often win
- **Interpretability** is critical (healthcare, finance, law) → linear models or decision trees
- **Limited compute resources** or strict latency requirements
- **Production debugging** is needed (neural networks are "black boxes")

### 🎯 Conclusion
For many African AI applications where data is scarce, budgets are limited, and interpretability matters (healthcare decisions, loan approvals, policy recommendations), **simpler models are often more appropriate**. Deep learning is a powerful tool, but it should not be the default choice. Always start simple and add complexity only when justified by data scale or problem complexity.

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.x | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Traditional ML models + preprocessing |
| TensorFlow / Keras | Neural network building |
| Matplotlib | Visualization |
| Google Colab | Development environment |

---

## 🚀 How to Run

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `first_neural_network_africa.ipynb`
3. Run all cells (`Runtime → Run all`)

**Or run locally:**
```bash
pip install pandas numpy matplotlib scikit-learn tensorflow
python first_neural_network_africa.py
