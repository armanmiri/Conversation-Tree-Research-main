# COVID-19 Twitter Conversation GNN Classifier

This project implements a Graph Neural Network (GNN) classifier designed to identify sensitive conversations in a COVID-19 Twitter dataset. The classifier analyzes the structure and content of Twitter conversations to determine if they contain sensitive content, based on the "possibly_sensitive" column in the provided CSV data.

## Project Overview

The classifier works by:
1. Processing and organizing Twitter conversation data into sensitive and non-sensitive categories
2. Converting these organized conversations into graph structures
3. Applying Graph Neural Network techniques to learn patterns
4. Classifying conversations as sensitive or non-sensitive

## Requirements

The project requires Python 3.7+ and several key packages. To install the dependencies, run:

```bash
pip install pandas numpy tqdm torch torch-geometric matplotlib seaborn networkx nltk scikit-learn sentence-transformers
```

Or in Jupyter notebook:

```python
%pip install pandas numpy tqdm torch torch-geometric matplotlib seaborn networkx nltk scikit-learn sentence-transformers
```

## Dataset Structure

The dataset is organized as follows:

1. **Raw Data**: Place your Twitter conversation CSV files in the `conversation csv files` folder
2. **Processed Data**: After running the processing step, files will be organized in:
   - `dataset/sensitive`: Contains conversations with at least one sensitive tweet
   - `dataset/nonsensitive`: Contains conversations with no sensitive tweets (but more than 1 tweet)

### CSV File Format

Each CSV file should represent a single conversation and include the following columns:
- `created_at`: Timestamp of the tweet
- `text`: Content of the tweet
- `conversation_id`: ID of the conversation
- `id`: ID of the tweet
- `mention.id`: User IDs mentioned in the tweet
- `author_id`: ID of the tweet author
- `in_reply_to_user_id`: ID of the user being replied to
- `is_reply`: Whether the tweet is a reply
- `possibly_sensitive`: Target variable indicating sensitivity (TRUE/FALSE)

## Complete Workflow

The project includes an integrated Jupyter notebook (`covid19_twitter_gnn_classifier.ipynb`) that handles all aspects of the workflow:

### 1. Data Processing
- Reads all CSV files from the `conversation csv files` folder
- Filters out CSV files with only 1 tweet and no sensitive content
- Categorizes files into sensitive and non-sensitive groups
- Creates a balanced 50/50 dataset with equal representation of each category

### 2. Graph Construction
- Converts each conversation to a graph representation
- Creates node features from tweet text using embeddings
- Establishes edges based on reply structure and mentions

### 3. Model Training
- Implements a Graph Attention Network (GAT) for conversation classification
- Trains the model on the balanced dataset
- Evaluates performance using accuracy, precision, recall, and F1 score

### 4. Prediction
- Applies the trained model to classify new conversations
- Provides prediction probabilities for sensitivity

## Usage

1. **Prepare Your Data**:
   - Create a folder named `conversation csv files` in the project root
   - Place your Twitter conversation CSV files in this folder

2. **Run the Integrated Notebook**:
   ```bash
   jupyter notebook covid19_twitter_gnn_classifier.ipynb
   ```

3. **Process the Data**:
   - Execute the data processing cells to organize your dataset
   - This will create sensitive and non-sensitive categories

4. **Train the Model**:
   - Run the training cells to build and train the GNN classifier
   - The model will be saved for later use

5. **Make Predictions**:
   - Use the provided functions to classify new conversations

## Customization Options

You can control various aspects of the processing and training:

- `max_files`: Limit the number of files to process
- `embedding_dim`: Set the dimension of text embeddings
- `balance_classes`: Ensure equal representation of sensitive and non-sensitive samples
- `batch_size` and `epochs`: Adjust training parameters

## Implementation Details

The implementation includes:
- Data preprocessing functions for Twitter text
- Conversation processing to filter and organize the dataset
- Conversion of conversation data to graph structures
- Text embedding generation (currently using random placeholders)
- A Graph Attention Network (GAT) model
- Training and evaluation procedures
- Visualization tools for graph analysis

## Next Steps

The current implementation is a proof of concept. Future improvements include:
- Processing larger datasets of conversations
- Implementing more sophisticated graph features
- Conducting extensive hyperparameter tuning
- Adding explainability methods for the GNN model

## License

This project is for academic research purposes. 