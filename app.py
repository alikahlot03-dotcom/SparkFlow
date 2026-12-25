import streamlit as stl

stl.set_page_config(page_title="Spark Service", layout="wide")

upload_page = stl.Page(
    "pages/Upload_Dataset.py",
    title="Upload Dataset",
    icon=":material/upload_file:",
    default=True,
)


History_page = stl.Page("pages/History.py", title="History", icon=":material/history:")


pages = {
    "Main Menu": [upload_page, History_page],
}


navigation = stl.navigation(pages, position="sidebar")


navigation.run()
