# 🌿 A Lightweight Crop Disease Classification and Evidence-Retrieval Framework

## Project Overview

This project presents a lightweight crop disease classification and evidence-retrieval framework that combines traditional Machine Learning, Deep Learning and text-based Information Retrieval.

The system identifies crop diseases from leaf images using MobileNetV3-Small and compares its performance with traditional machine learning algorithms, including Support Vector Machine (SVM), Random Forest and K-Nearest Neighbours (KNN).

Additionally, a TF-IDF-based information retrieval mechanism with cosine similarity retrieves relevant disease symptoms and management information from a curated knowledge base.

The project focuses on three crops:
- Tomato
- Potato
- Pepper

## Objectives

- Develop an image-based crop disease classification system.
- Compare traditional machine learning models with a lightweight deep learning architecture.
- Extract handcrafted image features using HOG and HSV.
- Implement MobileNetV3-Small for disease classification.
- Retrieve relevant disease information using TF-IDF and cosine similarity.
- Develop an interactive interface for disease prediction and information retrieval.

## Project Dataset

Large image datasets are hosted separately on Kaggle because of their storage requirements. The GitHub repository contains the source code, notebooks, documentation and experimental results.

### 1. PlantVillage Dataset — Main Dataset

**Dataset source:** PlantVillage

- Original dataset contains approximately 54,306 images.
- Contains 14 crop species and 38 healthy/disease categories.
- For this project, 2,250 selected images from 15 categories were used.
- Selected crops: Tomato, Potato and Pepper.

**Kaggle Dataset:** [INSERT YOUR PLANTVILLAGE KAGGLE LINK HERE]

Original dataset sources:
- [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1)
- [GitHub Repository](https://github.com/spMohanty/PlantVillage-Dataset)
- [Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage)

### 2. Plant Disease Recognition Dataset (PDR)

This dataset was explored during the initial project study.

- Collected version: 1,382 images.
- Categories: Healthy, Powdery and Rust.
- Not included in the final reported model evaluation.

**Kaggle Dataset:** [INSERT YOUR PDR KAGGLE LINK HERE]

### 3. Cassava Leaf Disease Dataset

This dataset was explored as an additional source for potential project expansion.

- Collected version: approximately 21,397 images.
- Five categories: four disease classes and one healthy class.
- Not included in the final reported model evaluation.

**Kaggle Dataset:** [INSERT YOUR CASSAVA KAGGLE LINK HERE]

**Note:** Only the selected PlantVillage images were used for the final reported classification experiments. PDR and Cassava were explored but not included in the final evaluation.

## Methodology

### 1. Image Preprocessing
- Image loading and resizing.
- RGB colour conversion.
- Training, validation and testing split.
- Image normalization and tensor conversion for deep learning.

### 2. Traditional Machine Learning

Handcrafted image features are extracted using:

- **HOG (Histogram of Oriented Gradients):** Captures image edges, shape and texture patterns.
- **HSV (Hue, Saturation and Value):** Represents colour information.

The extracted HOG and HSV features are combined and supplied to three classifiers:

- Support Vector Machine (SVM)
- Random Forest (RF)
- K-Nearest Neighbours (KNN)

### 3. Deep Learning

MobileNetV3-Small is implemented as the primary deep learning classifier for identifying 15 crop disease and healthy categories.

### 4. Evidence-Based Information Retrieval

A curated knowledge base contains disease-related information, including symptoms, management details and source references.

The retrieval component uses:
- TF-IDF vectorization.
- Cosine similarity.
- Ranking of relevant disease-information records.

### 5. Interactive Application

The interface allows users to:
- Upload a crop leaf image.
- View the predicted crop and disease category.
- View prediction confidence.
- Examine the top five predictions.
- Search for relevant disease symptoms and management information.

## Experimental Dataset Split

| Dataset subset | Number of images |
|---|---:|
| Training | 1,575 |
| Validation | 337 |
| Testing | 338 |
| **Total** | **2,250** |

## Model Performance

The following results were obtained on the common test set:

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| SVM (RBF) | 65.98% | 66.99% | 65.93% | 65.53% |
| Random Forest | 83.43% | 84.80% | 83.53% | 82.82% |
| KNN | 30.18% | 57.52% | 30.07% | 28.11% |
| MobileNetV3-Small | 84.02% | 85.68% | 84.01% | 83.67% |

MobileNetV3-Small achieved the highest reported accuracy, with Random Forest producing competitive performance.

## Technologies Used

- Python
- Jupyter Notebook
- PyTorch
- Scikit-learn
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-image
- TF-IDF
- Cosine Similarity
- IPyWidgets

## Repository Structure

```text
Crop-Disease-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_dataset_preprocessing.ipynb
│   ├── 02_hog_hsv_feature_extraction.ipynb
│   ├── 03_traditional_ml_models.ipynb
│   ├── 04_mobilenetv3_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_crop_disease_application.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── classification.py
│   └── information_retrieval.py
│
├── knowledge_base/
│   └── disease_information.csv
│
├── models/
│   └── README.md
│
├── results/
│   ├── model_comparison.csv
│   ├── confusion_matrix.png
│   ├── accuracy_comparison.png
│   └── precision_recall_f1_comparison.png
│
├── screenshots/
│   ├── application.png
│   └── prediction.png
│
└── docs/
    ├── architecture.png
    └── methodology.md
```

*The structure above is the intended organisation. Include only files that actually exist in the repository.*

## Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Crop-Disease-Classification.git
cd Crop-Disease-Classification
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download the datasets

Download the required PlantVillage dataset from the Kaggle link provided above.

Place the downloaded dataset inside the project data directory.

```text
data/
└── PlantVillage/
    ├── Tomato/
    ├── Potato/
    └── Pepper/
```

The folder names and structure should match the dataset-loading paths used in the notebooks.

### Step 4: Run the notebooks

Execute the notebooks in the following order:

1. Dataset preprocessing
2. HOG and HSV feature extraction
3. Traditional machine learning models
4. MobileNetV3-Small training
5. Model evaluation
6. Interactive application

If a trained model checkpoint is available, it can be loaded instead of training the model again.

## Limitations

- The final reported experiment uses a selected subset of PlantVillage.
- External field-image validation was not performed.
- Only 15 categories were evaluated.
- The retrieval knowledge base contains five disease-information records.
- TF-IDF similarity measures textual relevance and does not independently verify agricultural recommendations.

## Future Scope

- Expand the dataset using field-collected crop images.
- Improve cross-dataset disease recognition.
- Expand the disease knowledge base.
- Evaluate retrieval quality using a larger collection of queries and records.
- Explore visual explanation techniques such as Grad-CAM.

## Authors

- R L Sriyutha
- Soham Mandal
- Sumalatha Saleti
- Alluri Sai Sunanda

Department of Computer Science and Engineering  
SRM University-AP, Amaravati, Andhra Pradesh, India

## Acknowledgements

We acknowledge the creators and maintainers of the PlantVillage dataset and other publicly available plant disease datasets used during the initial exploration of this project.

## License and Dataset Attribution

The source code and project documentation are shared through this repository. Please refer to the original dataset providers for dataset licensing, attribution and usage restrictions.

---

**Repository:** GitHub  
**Dataset hosting:** Kaggle  
**Project domain:** Crop Disease Classification, Deep Learning and Information Retrieval
