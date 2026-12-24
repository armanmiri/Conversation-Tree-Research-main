# Training Guide: COVID-19 Twitter GNN Classifier

This guide provides detailed instructions for training the GNN classifier on your own dataset of COVID-19 Twitter conversations.

## Preparing Your Dataset

1. **Collect your CSV files**
   - Each CSV file should represent a single Twitter conversation
   - Files must contain the required columns: `created_at`, `text`, `conversation_id`, `id`, `mention.id`, `author_id`, `in_reply_to_user_id`, `is_reply`, and `possibly_sensitive`
   - The `possibly_sensitive` column is the target variable (TRUE/FALSE)

2. **Place files in the dataset folder**
   - Copy your CSV files to the `./dataset` folder
   - An example file is already provided to show the expected format

## Training Process

1. **Open the Jupyter notebook**
   ```bash
   jupyter notebook covid19_twitter_gnn_classifier.ipynb
   ```

2. **Run the initial setup cells**
   - Import libraries
   - Define preprocessing functions and GNN model architecture

3. **Navigate to Section 11: Full Dataset Training**
   - Run the cells that define the training functions

4. **Load all conversations from the dataset folder**
   ```python
   # Adjust parameters as needed
   conversations = load_all_conversations(dataset_folder='./dataset', max_files=None)
   ```
   - `max_files=None` to use all files, or specify a number to limit (e.g., `max_files=100`)
   - This will load all CSV files from the dataset folder

5. **Create the graph dataset**
   ```python
   # Adjust parameters as needed
   graph_dataset = create_graph_dataset(
       conversations, 
       embedding_dim=768, 
       max_samples=None, 
       balance_classes=True
   )
   ```
   - `embedding_dim=768`: Dimension for text embeddings
   - `max_samples=None`: Use all samples, or specify a number to limit
   - `balance_classes=True`: Ensure equal numbers of sensitive and non-sensitive samples

6. **Train the model**
   ```python
   # Adjust parameters as needed
   model, metrics = train_full_model(
       graph_dataset, 
       batch_size=32, 
       epochs=30
   )
   ```
   - `batch_size=32`: Number of samples per batch
   - `epochs=30`: Maximum number of training epochs
   - Early stopping is implemented to prevent overfitting

7. **Save the trained model**
   ```python
   save_model(model, 'covid19_twitter_gnn_model.pt')
   ```

## Using the Trained Model

Once your model is trained, you can use it to predict the sensitivity of new conversations:

```python
# Load a saved model
input_dim = 768  # Must match the dimension used during training
loaded_model = load_model(input_dim, 'covid19_twitter_gnn_model.pt')

# Make predictions on a new conversation
new_conversation_df = pd.read_csv('path_to_new_conversation.csv')
probability, prediction = predict_conversation_sensitivity(loaded_model, new_conversation_df)
print(f"Sensitivity probability: {probability:.4f}")
print(f"Prediction: {'Sensitive' if prediction == 1 else 'Not sensitive'}")
```

## Tips for Optimal Results

1. **Dataset Balancing**
   - Using `balance_classes=True` ensures an equal number of sensitive and non-sensitive samples
   - For imbalanced datasets, this prevents bias toward the majority class

2. **Training Performance**
   - If you have a GPU, the training will automatically use it
   - For large datasets, consider reducing `batch_size` if you encounter memory issues

3. **Evaluation Metrics**
   - The training function reports accuracy, precision, recall, and F1 score
   - For sensitive content detection, pay particular attention to precision and recall

4. **Hyperparameter Tuning**
   - The default parameters provide a good starting point
   - For optimal results, consider experimenting with:
     - Learning rate (default: 0.001)
     - Hidden dimensions (default: 64)
     - Number of attention heads (default: 8)
     - Dropout rate (default: 0.5) 