# IST 688: Building Human-Centered AI Applications

Labs and homework for **IST 688** at Syracuse University, built as one Streamlit multipage app. The menu on the left has two sections, **Labs** and **Homework**.

Author: Lulu Massasi

## What is in it

| Section | Pages | Topic |
|---|---|---|
| Labs | Lab 1 to Lab 11 (`Labs/`) | Document Q&A, chatbots, a What to Wear bot, PDF retrieval with ChromaDB, LangChain, reranking (SciFact), multimodal, long-term memory, multi-agent |
| Homework | HW1 to HW5, HW7 (`HW/`) | HW1 document Q&A, HW2 URL summarisation, HW3 URL discussion chatbot, HW4 and HW5 Syracuse student organization chatbot, HW7 news reporting chatbot |

There is no HW6 page in this repo.

## Folder map

```
streamlit_app.py      the app: navigation for Labs and Homework
Labs/                 Lab1.py ... Lab11.py, LabMultimodal.py
HW/                   HW1.py ... HW5.py, HW7.py
Lab-04-Data/          syllabus PDFs used by Lab 4
Lab-07-Data/          SciFact data used by Lab 8
ChromaDB_for_Lab/     saved vector store for Lab 4
HW-04-Data/           saved student organization web pages used by HW4 and HW5
ChromaDB_for_HW5/     saved vector store for HW5
Chroma_for_HW7/       news.csv used by HW7
requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The pages call LLM providers (OpenAI, Anthropic, Google), so you need your own API keys. Put them in `.streamlit/secrets.toml` (already git-ignored), for example:

```toml
OPENAI_API_KEY = "your key here"
```

Never commit keys to GitHub.

## History

This repo now holds the course work that used to be in `IST-688hwork`, `Homework-7`, `IST-688-Homework`, `document-qa` and `document-qa-1`. Those repos are older copies and can be archived.
