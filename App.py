import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

# --- Data Loading & Cleaning ---
@st.cache_data
def load_and_clean_data():
    # Load the dataset
    df = pd.read_csv('metadata.csv')
    
    # Remove rows with missing publish_time
    df = df.dropna(subset=['publish_time'])
    
    # Convert publish_time to datetime
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df = df.dropna(subset=['publish_time'])
    
    # Extract year
    df['year'] = df['publish_time'].dt.year
    
    # Add abstract word count
    df['abstract_word_count'] = df['abstract'].fillna('').apply(lambda x: len(x.split()))
    
    return df

df = load_and_clean_data()

# --- Data Exploration ---
st.subheader("Data Overview")
st.write("First five rows of the cleaned dataset:")
st.write(df.head())

st.write(f"Total papers: {df.shape[0]}")
st.write(f"Columns: {list(df.columns)}")

# --- Interactive Year Range Selection ---
min_year, max_year = int(df['year'].min()), int(df['year'].max())
year_range = st.slider("Select year range", min_year, max_year, (min_year, max_year))

filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# --- Publications by Year ---
st.subheader("Publications by Year")
year_counts = filtered['year'].value_counts().sort_index()
fig1, ax1 = plt.subplots()
ax1.bar(year_counts.index, year_counts.values, color='skyblue')
ax1.set_xlabel('Year')
ax1.set_ylabel('Number of Papers')
ax1.set_title('Publications by Year')
st.pyplot(fig1)

# --- Top Journals ---
st.subheader("Top Journals Publishing COVID-19 Research")
top_journals = filtered['journal'].value_counts().head(10)
fig2, ax2 = plt.subplots()
sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax2, palette='viridis')
ax2.set_xlabel('Number of Papers')
ax2.set_ylabel('Journal')
ax2.set_title('Top Journals')
st.pyplot(fig2)

# --- Word Cloud of Paper Titles ---
st.subheader("Word Cloud of Paper Titles")
titles = ' '.join(filtered['title'].dropna())
if titles:
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(titles)
    fig3, ax3 = plt.subplots(figsize=(10,5))
    ax3.imshow(wordcloud, interpolation='bilinear')
    ax3.axis('off')
    st.pyplot(fig3)
else:
    st.write("No titles available for word cloud.")

# --- Distribution by Source ---
st.subheader("Distribution of Paper Counts by Source")
source_counts = filtered['source_x'].value_counts().head(10)
fig4, ax4 = plt.subplots()
sns.barplot(x=source_counts.values, y=source_counts.index, ax=ax4, palette='mako')
ax4.set_xlabel('Number of Papers')
ax4.set_ylabel('Source')
ax4.set_title('Top Sources')
st.pyplot(fig4)

# --- Show Sample Data ---
st.subheader("Sample Data")
st.write(filtered.head())

# --- Comments ---
st.markdown("""
**Code Comments:**
- Data is loaded and cleaned at the start (missing dates removed, dates converted, abstract word count added).
- Interactive slider lets you filter by publication year.
- Visualizations update based on your selection.
- Top journals, sources, and word cloud help summarize the dataset.
""")