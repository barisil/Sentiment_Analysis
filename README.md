# Yelp Reviews Sentiment Analysis and Star Rating Prediction

This project is an end-to-end natural language processing (NLP) and deep learning study aimed at analyzing sentiment and predicting star ratings (1 to 5) from user reviews using the **Yelp Review Full** dataset[cite: 1].

## 📋 Project Overview & Workflow

The pipeline consists of the following key stages:
1. **Data Loading & EDA (Exploratory Data Analysis):** Fetching the dataset via Hugging Face's `datasets` library[cite: 1]. Visualizing the distribution of text lengths, word counts, and star ratings using Seaborn/Matplotlib[cite: 1].
2. **Text Preprocessing:** 
   - Cleaning punctuation, numbers, URLs, hashtags, and mentions using regular expressions (`re`)[cite: 1].
   - Lowercasing, removing stop words, and performing lemmatization using `spaCy`[cite: 1].
   - Detecting and filtering out text length outliers using the Interquartile Range (IQR) method[cite: 1].
3. **Feature Extraction (Vectorization):** Converting processed text into numerical matrices using the `TF-IDF Vectorizer` with a maximum of 20,000 features and ngram ranges of (1,2)[cite: 1].
4. **Modeling & Hyperparameter Tuning:** Building and optimizing Artificial Neural Network (ANN) architectures using `Keras/TensorFlow`[cite: 1]. Tuning hyperparameters such as neuron count, activation functions, dropout rates, epochs, and batch sizes[cite: 1].
5. **Model Validation:** Assessing performance metrics using a Confusion Matrix, Precision, Recall, and F1-Score[cite: 1].

---

## 🛠️ Tech Stack

* **Python 3.12+**[cite: 1]
* **Data Processing & NLP:** `pandas`, `numpy`, `spaCy`, `nltk`, `scikit-learn`[cite: 1]
* **Deep Learning:** `tensorflow` / `keras`[cite: 1]
* **Visualization:** `matplotlib`, `seaborn`, `wordcloud`[cite: 1]
* **Dataset Source:** Hugging Face (`Yelp/yelp_review_full`)[cite: 1]

---

## 🧠 Modeling Process & Hyperparameter Tuning

To discover the optimal architecture, consecutive deep learning experiments were carried out:

1. **Neuron Count Analysis:** Evaluated single-layer models with 128, 64, and 32 neurons[cite: 1]. Models with 64 and 32 neurons achieved slightly better test accuracy (0.50) than 128 neurons (0.49), leading to the choice of 64 neurons[cite: 1].
2. **Activation Function Comparison:** Tested `ReLU` (0.49), `Tanh` (0.50), and `Sigmoid` (0.54) activation functions[cite: 1]. The **Sigmoid** function significantly outperformed the others and was selected for further development[cite: 1].
3. **Layer Depth and Dropout Regularization:** Introduced dropout layers to prevent overfitting[cite: 1]. Increasing the dropout rate to `0.4` in a 64 -> 32 neuron architecture boosted overall test accuracy to **0.56**[cite: 1]. Adding a third layer (128 -> 64 -> 32) did not yield any performance gain[cite: 1].
4. **Optimizer, Epochs, and Batch Size Experiments:** Compared `Adam` and `RMSprop` optimizers, where `Adam` (0.55) proved much superior to `RMSprop` (0.43)[cite: 1]. Altering batch sizes (128, 64, 32) or increasing epochs (10, 20, 30) demonstrated no visible impact on accuracy[cite: 1].

### 🏆 Final Model Architecture
* **Input Layer:** Dense (64 Neurons, Sigmoid Activation)[cite: 1]
* **Regularization:** Dropout (0.4)[cite: 1]
* **Hidden Layer:** Dense (32 Neurons, Sigmoid Activation)[cite: 1]
* **Regularization:** Dropout (0.4)[cite: 1]
* **Output Layer:** Dense (5 Classes, Softmax Activation)[cite: 1]
* **Compilation Details:** `optimizer='adam'`, `loss='categorical_crossentropy'`[cite: 1]

---

## 📊 Evaluation & Performance Metrics

The optimized model achieved a **Test Accuracy of 56%**[cite: 1]. For a challenging 5-class fine-grained text classification task, the model displays a structurally balanced behavior[cite: 1].

### Classification Report (Final Model)
| Star Rating / Class | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **1 Star (0)** | 0.69 | 0.74 | 0.72 | 2000 |
| **2 Stars (1)** | 0.49 | 0.47 | 0.48 | 2000 |
| **3 Stars (2)** | 0.47 | 0.46 | 0.47 | 2000 |
| **4 Stars (3)** | 0.48 | 0.48 | 0.48 | 2000 |
| **5 Stars (4)** | 0.64 | 0.64 | 0.64 | 2000 |
| **Overall Metrics** | **0.55** | **0.56** | **0.56** | **10000** |

*Analysis shows that the model is highly effective at distinguishing explicit negative (1-star) and positive (5-star) emotions[cite: 1]. Mild or neutral sentiments (2, 3, and 4-star ratings) yield lower performance due to overlapping vocabulary and nuanced text similarities[cite: 1].*

---

## 🔮 Custom Input Testing

The trained pipeline successfully infers accurate ratings for completely unseen evaluation phrases:

* **Input:** `"The food and ambiance at this restaurant were fantastic!"`[cite: 1]
  * **Predicted Star Rating:** `5` 🌟[cite: 1]
* **Input:** `"The food and ambiance at this restaurant were terrible and I don't like it!"`[cite: 1]
  * **Predicted Star Rating:** `1` 🌟[cite: 1]
