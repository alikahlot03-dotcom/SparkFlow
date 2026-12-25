import streamlit as st
from services.job_service import load_jobs

st.title("Job History")

jobs = load_jobs()

if not jobs:
    st.info("No jobs submitted yet.")

else:
    for job in reversed(jobs):
        st.divider()

        st.subheader(f"Job #{job['id']}")
        st.write(f"Dataset: {job['dataset']}")
        st.write(f"Status: {job['status']}")
        st.write(f"Created At: {job['created_at']}")

        if st.button("View Details", key=f"job_{job['id']}"):
            st.session_state.selected_job = job
            st.session_state.show_details = True

if st.session_state.get("show_details", False):

    job = st.session_state.selected_job

    st.divider()
    st.header(f"Job #{job['id']} Details")

    st.subheader("Data Preparation")

if job["preparations"]:
    for operation in job["preparations"]:
        st.write(f"- {operation}")
else:
    st.write("No operations selected")


st.subheader("Data Analytics")

if job["analytics"]:
    for task in job["analytics"]:
        st.write(f"- {task}")
else:
    st.write("No tasks selected")

    st.write(f"Status: {job['status']}")
    st.write(f"Created At: {job['created_at']}")

    if st.button("Back to History"):
        st.session_state.show_details = False
        st.rerun()
