
# TextPredict AI — Nebula + Nexus

An intelligent Natural Language Processing (NLP) and Data Analytics platform for autocomplete, autocorrect, next-word prediction and algorithm performance analysis.

## Project Overview

TextPredict AI analyzes English language patterns to generate word suggestions, correct spelling errors and evaluate NLP algorithm performance through an interactive Streamlit dashboard.

## Features

- Smart autocomplete
- Word and sentence autocorrection
- Bigram next-word prediction
- Exploratory data analysis
- Interactive data visualizations
- Algorithm performance comparison
- User experience and feedback analytics
- Premium Nebula + Nexus UI/UX design
- Downloadable analytics reports

## Algorithms

### Autocomplete

- Prefix Search
- Frequency Search
- Trie Search

### Autocorrect

- Levenshtein Distance
- Damerau-Levenshtein Distance
- RapidFuzz Similarity
- Frequency-based Correction

### Next Word Prediction

- Bigram Language Model

## Dataset

NLTK Brown Corpus, selected as an alternative dataset for English language analysis.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- NLTK
- RapidFuzz
- Plotly
- Matplotlib
- Seaborn
- WordCloud

## Performance Metrics

- Top-1 Accuracy
- Top-5 Accuracy
- Mean Reciprocal Rank (MRR)
- Average Response Time
- Suggestion Acceptance Rate
- User Satisfaction

## Installation

Install the dependencies:

    pip install -r requirements.txt

Download the dataset:

    python download_dataset.py

Preprocess the dataset:

    python src/preprocessing.py

Run algorithm evaluation:

    python src/evaluation.py

Launch the application:

    python -m streamlit run app.py

## Limitations

The historical corpus may not contain modern technical vocabulary. Spelling correction is primarily vocabulary-based, and next-word prediction uses a bigram model. Evaluation results represent an initial benchmark.

## Developer

Shobana R

M.Sc. Data Analytics

## Project Status

Developed for NLP and Data Analytics portfolio demonstration.
