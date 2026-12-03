# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset
Named Entity Recognition (NER) is a sequence-tagging NLP task that identifies and classifies key entities in unstructured text—such as person names, organizations, locations, and dates—into predefined entity tags. In this experiment, a Bidirectional Long Short-Term Memory (BiLSTM) network is developed to capture both past and future word context in a sentence and predict the corresponding entity tag for each token.

The model is trained on the annotated NER Dataset (ner_dataset.csv), which contains sentence numbers, tokenized words, and BIO-style entity tags (such as O, B-per, I-per, B-org, B-geo, B-tim, etc.).

## DESIGN STEPS
### STEP 1: 
Load data, create word/tag mappings, and group sentences.

### STEP 2: 
Convert sentences to index sequences, pad to fixed length, and split into training/testing sets.

### STEP 3: 
Define dataset and DataLoader for batching.

### STEP 4: 
Build a bidirectional LSTM model for sequence tagging.

### STEP 5: 
Train the model over multiple epochs, tracking loss.

### STEP 6: 
Evaluate model accuracy, plot loss curves, and visualize predictions on a sample.





## PROGRAM

### Name: Jayagar.T

### Register Number:212224220042

```python



```

### OUTPUT

## Loss Vs Epoch Plot

Include your plot here

### Sample Text Prediction
Include your sample text prediction here

## RESULT
Include your result here
