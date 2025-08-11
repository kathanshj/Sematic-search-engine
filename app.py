import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np
import re

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Semantic Hotel & Restaurant Search",
    page_icon="🏨",
    layout="wide",
)

# --- MODEL & DATA LOADING (with caching) ---

# Cache the model loading, so it doesn't reload on every interaction.
@st.cache_resource
def load_model():
    """Loads the SentenceTransformer model."""
    # Using 'all-MiniLM-L6-v2' - a good balance of performance and size
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Cache the data loading and processing to speed up the app.
@st.cache_data
def load_and_process_data(filepath):
    """Loads, cleans, and prepares the dataset."""
    try:
        # Use a different encoding in case of parsing errors with the default UTF-8
        df = pd.read_csv(filepath, encoding='latin1')
    except FileNotFoundError:
        st.error(f"Error: The file '{filepath}' was not found. Please make sure it's in the same directory as the app.py file.")
        return None
    except Exception as e:
        st.error(f"An error occurred while reading the CSV file: {e}")
        return None


    # --- Data Cleaning and Preparation for the new dataset ---
    # We need a single text field to perform the semantic search on.
    # Let's combine relevant columns from the new dataset into a single 'description' column.
    
    # Fill missing values with empty strings to avoid errors during concatenation
    df['Cuisine'] = df['Cuisine'].fillna('')
    df['Location'] = df['Location'].fillna('')
    df['City'] = df['City'].fillna('')
    df['Name'] = df['Name'].fillna('')

    # Create a comprehensive description for each listing
    # This combines the name, cuisine, and location info into one string for the model to analyze.
    df['search_description'] = df['Name'] + ". Cuisine: " + df['Cuisine'] + ". Located at: " + df['Location'] + ", " + df['City']
    
    # Keep only essential columns for display and searching
    # Note the change from lowercase to the new dataset's column names (e.g., 'Name', 'Cuisine')
    df_processed = df[['Name', 'Cuisine', 'Location', 'City', 'search_description']].copy()
    
    # Remove duplicates to ensure clean search results
    df_processed.drop_duplicates(subset=['Name', 'Location', 'City'], inplace=True)
    df_processed.reset_index(drop=True, inplace=True)
    
    return df_processed

# Cache the embedding generation
@st.cache_data
def create_embeddings(_df_processed):
    """Creates sentence embeddings for the hotel/restaurant descriptions."""
    if _df_processed is not None and 'search_description' in _df_processed.columns:
        # The model.encode() method converts text into a numerical vector (embedding)
        corpus_embeddings = model.encode(_df_processed['search_description'].tolist(), convert_to_tensor=True)
        return corpus_embeddings
    return None


# --- Load all data and create embeddings ---
processed_df = load_and_process_data('listings_data.csv')
corpus_embeddings = None
if processed_df is not None:
    corpus_embeddings = create_embeddings(processed_df)


# --- SEARCH FUNCTION ---
def search(query, top_k=10):
    """
    Performs a hybrid search. It checks for complex logical patterns (like 'either/or' 
    and negations) and applies rules. If no rules match, it falls back to semantic search.
    """
    if processed_df is None or corpus_embeddings is None:
        return pd.DataFrame()  # Return empty dataframe if data isn't loaded

    query_lower = query.lower()
    
    # --- Rule 1: Handling "Either/Or" Disjunction ---
    either_or_match = re.search(r'\beither\b\s*(\w+)\s*\bor\b\s*(\w+)', query_lower)
    if either_or_match:
        city1 = either_or_match.group(1)
        city2 = either_or_match.group(2)
        
        # Remove the logical part to get the core search query
        positive_query = re.sub(r'either\s*\w+\s*or\s*\w+', '', query, flags=re.IGNORECASE).strip()
        
        initial_results = search_semantic(positive_query, top_k=200)
        
        # Filter for results that are in EITHER city1 OR city2
        final_results = initial_results[
            initial_results['City'].str.contains(city1, case=False, na=False) |
            initial_results['City'].str.contains(city2, case=False, na=False)
        ]
        return final_results.head(top_k)

    # --- Rule 2: Handling "Not/Neither/Nor" Negation ---
    # Updated regex to include 'neither' and 'nor'
    negation_match = re.search(r'\b(not|neither|nor)\b\s*(?:in\s+)?(\w+)', query_lower)
    if negation_match:
        city_to_exclude = negation_match.group(2) # group(2) now captures the city
        
        # Perform a broad semantic search first, without the negative part
        positive_query = re.sub(r'(not|neither|nor)\s*(?:in\s+)?\w+', '', query, flags=re.IGNORECASE).strip()
        
        initial_results = search_semantic(positive_query, top_k=200)
        
        # Filter out the results from the excluded city
        final_results = initial_results[~initial_results['City'].str.contains(city_to_exclude, case=False, na=False)]
        
        return final_results.head(top_k)

    # --- Fallback: Standard Semantic Search ---
    return search_semantic(query, top_k)

def search_semantic(query, top_k=10):
    """Performs the core semantic search."""
    # 1. Encode the user's query into a vector
    query_embedding = model.encode(query, convert_to_tensor=True)

    # 2. Use 'util.semantic_search' to find the most similar embeddings
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)
    hits = hits[0]  # Get the results for the first query

    # 3. Get the indices and scores of the top hits
    top_indices = [hit['corpus_id'] for hit in hits]
    scores = [hit['score'] for hit in hits]

    # 4. Retrieve the matching listings from the DataFrame
    results_df = processed_df.iloc[top_indices].copy()
    results_df['score'] = scores
    
    return results_df


# --- STREAMLIT UI LAYOUT ---

st.title("🏨 Semantic Search for Hotels & Restaurants")
st.markdown("""
Welcome! This prototype demonstrates an intelligent search engine that understands the *meaning* and *logic* behind your words.

**Try queries like:**
- *"Restaurants in **either** Mumbai **or** Delhi"*
- *"Luxury hotels **neither** in Noida **nor** Gurgaon"*
- *"A quiet place for a family dinner"*
""")

# --- Search Bar ---
search_query = st.text_input("Search for hotels and restaurants...", "", key="search_bar")

if st.button("Search", key="search_button") or search_query:
    if not search_query.strip():
        st.warning("Please enter a search query.")
    elif processed_df is None:
        st.error("Data could not be loaded. Please check the 'listings_data.csv' file.")
    else:
        with st.spinner("Finding the best spots for you..."):
            results = search(search_query, top_k=10)

            if not results.empty:
                st.subheader("Here's what I found:")
                
                # --- Display Results in Cards ---
                for index, row in results.iterrows():
                    # Combine Location and City for a full address
                    full_address = f"{row['Location']}, {row['City']}"
                    
                    # Use Markdown and CSS for styling the cards
                    st.markdown(
                        f"""
                        <div style="border: 1px solid #e1e1e1; border-radius: 10px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                            <h3 style="margin-bottom: 5px;">{row['Name']}</h3>
                            <p style="color: #666; font-size: 0.9em; margin-bottom: 10px;">📍 {full_address}</p>
                            <p style="font-size: 0.9em; color: #888;"><b>Cuisine:</b> {row['Cuisine']}</p>
                            <p style="background-color: #f0f2f6; border-radius: 5px; padding: 5px; font-size: 0.8em;">
                                <b>Semantic Match Score:</b> {row['score']:.2f}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            else: 
                st.info("I couldn't find any matches for your query. Please try rephrasing it.")

st.markdown("---")