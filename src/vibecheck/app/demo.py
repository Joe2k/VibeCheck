"""Streamlit demo: VibeCheck (S4) next to keyword search (S1). Layout only; logic arrives in Task 28.

uv run poe demo
"""

import streamlit as st

st.set_page_config(page_title="VibeCheck", page_icon="☕")
st.title("VibeCheck")
st.caption("Search SF cafes, restaurants and bars the way you talk.")
query = st.text_input("Search", placeholder="boujee dinner spot")
if query:
    st.info("Search isn't wired up yet (Task 28).")
