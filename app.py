import streamlit as st
from uuid import uuid4
from langgraph.checkpoint.sqlite import SqliteSaver
from graph import build_graph


st.set_page_config(
    page_title="Research Agent",
    page_icon="🔍",
    layout="wide"
)

st.title("Research Agent")
st.caption("AI-powered research using LangGraph and Groq")

if "result" not in st.session_state:
    st.session_state.result = None

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
    
    
with st.form("research_form"):
    question = st.text_area(
        "What do you want to research?",
        placeholder="Explain how retrieval-augmented generation works...",
        height=120
    )

    submitted = st.form_submit_button(
        "Start Research",
        type="primary"
    )
    
    
if submitted:
    if not question.strip():
        st.warning("Please enter a research question.")

    else:
        st.session_state.result = None
        thread_id = str(uuid4())
        st.session_state.thread_id = thread_id

        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 30
        }

        try:
            with st.spinner("Researching your question..."):
                with SqliteSaver.from_conn_string("research.db") as checkpointer:

                    graph = build_graph(checkpointer=checkpointer)

                    result = graph.invoke(
                        {"question": question.strip()},
                        config
                    )

                    st.session_state.result = result

        except Exception as e:
            st.error("Research execution failed.")
            st.exception(e)
            
if st.session_state.result is not None:
    result = st.session_state.result

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Status", result["status"].title())
    col2.metric("Sub-questions", len(result.get("sub_questions", [])))
    col3.metric("Retries", result.get("retry_count", 0))

    if result["status"] == "success":
        st.success("Research completed successfully.")
    else:
        st.warning("Research did not pass quality validation.")

    st.markdown(result["final_report"])

    with st.expander("Session Details"):
        st.code(st.session_state.thread_id)