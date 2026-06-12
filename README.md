# 📊 AutoAnalyst AI

**AutoAnalyst AI** is an AI-powered automated data analysis and business advisory tool designed for business managers and owners. By combining **Google Gemini** (`gemini-3.1-flash-lite`) and **LangChain's Pandas Agent**, this application translates complex tabular data into conversational, strategic business insights and interactive visualizations—without requiring any programming or SQL knowledge.

---

## 🌟 Key Features

1. **📁 Multi-Format Dataset Upload**
   * Supports `.csv`, `.xls`, and `.xlsx` files.
   * Upload multiple files simultaneously for comprehensive business analytics.

2. **🧹 Automated Data Cleaning (`Auto-Clean`)**
   * Automatic column name standardization.
   * Handles missing values intelligently (median for numerical columns, default placeholders for categorical columns).
   * Column deduplication and automatic datetime parsing.

3. **🤖 AI Smart Merge**
   * Automatically analyzes schema, column names, and business context using Google Gemini to determine optimal join keys and join strategies (inner, left, outer) across multiple tables.
   * Also supports manual stacking/joining.

4. **💬 Conversational Business Advisor Chatbot**
   * Ask questions in natural language (Bahasa Indonesia).
   * Powered by LangChain's Pandas Dataframe Agent, executing Python code locally on your dataset.
   * Explains insights in plain, non-technical language suited for executive presentations.

5. **📈 Interactive Plotly Charts**
   * Dynamically generates and renders relevant charts (Scatter Plot, Histogram, Box Plot, Funnel, Area Chart, Treemap) based on the user's questions.

---

## 🛠️ Technology Stack

* **Frontend & UI:** [Streamlit](https://streamlit.io/)
* **AI & LLM Orchestration:** [LangChain](https://www.langchain.com/) & [Google Generative AI (Gemini 3.1 Flash Lite)](https://ai.google.dev/)
* **Data Processing:** [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/)
* **Visualizations:** [Plotly](https://plotly.com/)

---

## 🚀 Getting Started

### 📋 Prerequisites
* Python 3.9 or higher installed.
* A Google Gemini API Key. You can get one from [Google AI Studio](https://aistudio.google.com/).

### 💻 Installation & Setup

1. **Clone or Download this repository:**
   ```bash
   git clone <your-repository-url>
   cd AutoAnalyst-AI
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Linux/MacOS
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   * Copy the `.env.example` file to create a `.env` file:
     ```bash
     cp .env.example .env
     ```
   * Open `.env` and replace `your_gemini_api_key_here` with your actual Google Gemini API key:
     ```env
     GOOGLE_API_KEY=AIzaSy...your-api-key...
     ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

---

## 🛡️ License

This project is licensed under the MIT License - see the LICENSE file for details.
