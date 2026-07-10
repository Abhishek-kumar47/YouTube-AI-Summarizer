import os
from urllib.parse import urlparse, parse_qs

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain_core.prompts import PromptTemplate


# ======================================================
# Load Environment Variables
# ======================================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


if not groq_api_key:
    st.error("GROQ_API_KEY not found in environment variables.")
    st.stop()


# ======================================================
# LLM Configuration
# ======================================================

llm = ChatGroq(
    api_key=groq_api_key,
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ======================================================
# Custom Summarization Prompt
# ======================================================

summary_prompt = PromptTemplate(
    input_variables=["text"],
    template="""

You are an expert AI video summarizer.

Summarize the following YouTube transcript.

Follow these rules:

1. Extract the main concepts.
2. Keep important technical details.
3. Remove unnecessary repetition.
4. Use bullet points.
5. Include examples if mentioned.

Transcript:

{text}

Detailed Summary:

"""
)


refine_prompt = PromptTemplate(
    input_variables=["text", "existing_answer"],
    template="""

You are improving an existing summary.

Existing Summary:

{existing_answer}


New Transcript Section:

{text}


Improve the summary by:
- Adding important missing information
- Removing redundant information
- Keeping it concise and structured


Updated Summary:

"""
)


# ======================================================
# Summarization Chains
# ======================================================

stuff_chain = load_summarize_chain(
    llm=llm,
    chain_type="stuff",
    prompt=summary_prompt
)


map_reduce_chain = load_summarize_chain(
    llm=llm,
    chain_type="map_reduce",
    map_prompt=summary_prompt,
    combine_prompt=summary_prompt
)


refine_chain = load_summarize_chain(
    llm=llm,
    chain_type="refine",
    question_prompt=summary_prompt,
    refine_prompt=refine_prompt
)



# ======================================================
# Summarization Functions
# ======================================================

def summarize_stuff(documents):

    response = stuff_chain.invoke(documents)

    return response["output_text"]



def summarize_map_reduce(documents):

    response = map_reduce_chain.invoke(documents)

    return response["output_text"]



def summarize_refine(documents):

    response = refine_chain.invoke(documents)

    return response["output_text"]



# ======================================================
# Helper Functions
# ======================================================

def extract_video_id(url):

    parsed_url = urlparse(url)


    if parsed_url.netloc in [
        "youtube.com",
        "www.youtube.com"
    ]:

        query_params = parse_qs(parsed_url.query)

        return query_params.get(
            "v",
            [None]
        )[0]


    elif parsed_url.netloc == "youtu.be":

        return parsed_url.path.lstrip("/")


    return None



def get_transcript(video_id):

    try:

        ytt_api = YouTubeTranscriptApi()

        transcript = ytt_api.fetch(video_id)


        transcript_text = " ".join(
            chunk.text
            for chunk in transcript
        )


        return transcript_text


    except Exception as e:

        raise Exception(
            f"Could not fetch transcript: {e}"
        )



def split_transcript(transcript):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=200

    )


    documents = splitter.create_documents(
        [transcript]
    )


    return documents



# ======================================================
# Streamlit UI
# ======================================================

st.set_page_config(

    page_title="YouTube AI Summarizer",

    page_icon="🎥",

    layout="centered"

)



st.title(
    "🎥 YouTube AI Summarizer"
)


st.write(
    "Summarize YouTube videos using Stuff, MapReduce and Refine techniques."
)



youtube_url = st.text_input(
    "Enter YouTube URL"
)



summary_method = st.selectbox(

    "Choose Summarization Method",

    [

        "Stuff",

        "MapReduce",

        "Refine"

    ]

)



summarize_button = st.button(
    "Generate Summary"
)



# ======================================================
# Main Execution
# ======================================================


if summarize_button:


    if not youtube_url:

        st.warning(
            "Please enter YouTube URL"
        )

        st.stop()



    video_id = extract_video_id(
        youtube_url
    )


    if not video_id:

        st.error(
            "Invalid YouTube URL"
        )

        st.stop()



    try:


        with st.spinner(
            "Fetching transcript and generating summary..."
        ):


            transcript = get_transcript(
                video_id
            )


            documents = split_transcript(
                transcript
            )



            if summary_method == "Stuff":

                summary = summarize_stuff(
                    documents
                )


            elif summary_method == "MapReduce":

                summary = summarize_map_reduce(
                    documents
                )


            elif summary_method == "Refine":

                summary = summarize_refine(
                    documents
                )



        st.success(
            "Summary Generated Successfully!"
        )


        st.subheader(
            "📌 Summary"
        )


        st.write(
            summary
        )



    except Exception as e:


        st.error(
            str(e)
        )