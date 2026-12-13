import streamlit as st

# ── Labs ──────────────────────────────────────────────────────────────────────
Lab1 = st.Page("Labs/Lab1.py", title="Lab 1", icon=":material/looks_one:")
Lab2 = st.Page("Labs/Lab2.py", title="Lab 2", icon=":material/looks_two:")
Lab3 = st.Page("Labs/Lab3.py", title="Lab 3", icon=":material/looks_3:")
Lab4 = st.Page("Labs/Lab4.py", title="Lab 4", icon=":material/looks_4:")
Lab5 = st.Page("Labs/Lab5.py", title="Lab 5", icon=":material/looks_5:")
Lab6 = st.Page("Labs/Lab6.py", title="Lab 6 - LangChain")
Lab8 = st.Page("Labs/Lab8.py", title="Lab 8 - LabRerank")
LabMM = st.Page("Labs/LabMultimodal.py", title="Lab 9 - Multimodal", icon=":material/perm_media:")
Lab10 = st.Page("Labs/Lab10.py", title="Lab 10 - Longterm memory")
Lab11 = st.Page("Labs/Lab11.py", title="Lab 11 - Multi-Agent")

# ── Homework ──────────────────────────────────────────────────────────────────
HW1 = st.Page("HW/HW1.py", title="HW1", icon=":material/looks_one:")
HW2 = st.Page("HW/HW2.py", title="HW2", icon=":material/looks_two:")
HW3 = st.Page("HW/HW3.py", title="HW3", icon=":material/looks_3:")
HW4 = st.Page("HW/HW4.py", title="HW4", icon=":material/looks_4:")
HW5 = st.Page("HW/HW5.py", title="HW5", icon=":material/looks_5:")
HW7 = st.Page("HW/HW7.py", title="HW7 - News search")

pg = st.navigation({
    "Labs": [Lab11, Lab10, LabMM, Lab8, Lab6, Lab5, Lab4, Lab3, Lab2, Lab1],
    "Homework": [HW7, HW5, HW4, HW3, HW2, HW1],
})
pg.run()
