import json
import random

import streamlit as st

from gemini_client import evaluate_answer
from vector_store import create_vector_store, retrieve_context


st.set_page_config(page_title="Real Estate Tutor Bot", layout="centered")

st.title("Real Estate Quiz / Tutor Bot")
st.write("Learn real estate concepts through interactive property-based questions.")

with open("data/listings.json", "r", encoding="utf-8") as f:
    listings = json.load(f)

if not listings:
    st.error("No listings found in data/listings.json")
    st.stop()

# Keep one property stable across reruns. This prevents answer validation
# from changing listing details when the submit button is clicked.
if "current_property_idx" not in st.session_state:
    st.session_state.current_property_idx = random.randrange(len(listings))

if st.button("New Random Property"):
    st.session_state.current_property_idx = random.randrange(len(listings))
    st.rerun()

property_data = listings[st.session_state.current_property_idx]

st.markdown("---")
st.subheader("Property Details")
st.write(f"Location: {property_data['location']}")
st.write(f"Price: INR {property_data['price']}")
st.write(f"Carpet Area: {property_data['carpet_area_sqft']} sqft")
st.write(f"Type: {property_data['property_type']}")
st.write(f"Legal Status: {property_data['legal_status']}")
st.write(f"Expected Rent: INR {property_data['expected_rent']}/month")
st.markdown("---")

question_type = st.selectbox(
    "Choose Question Type",
    ["Rental Yield", "Price per Sqft", "Legal Risk", "Investment Decision"],
)

st.subheader("Question")


@st.cache_resource
def get_vector_store():
    return create_vector_store()


try:
    index, chunks = get_vector_store()
except Exception as exc:
    st.error(f"Setup error: {exc}")
    st.stop()

if question_type == "Rental Yield":
    st.write("Calculate the rental yield (%) for this property.")
    user_answer = st.number_input(
        "Enter your answer (in %)", min_value=0.0, step=0.1, key="answer_rental_yield"
    )

    if st.button("Submit Answer", key="submit_rental_yield"):
        annual_rent = property_data["expected_rent"] * 12
        correct_yield = (annual_rent / property_data["price"]) * 100

        if abs(user_answer - correct_yield) < 0.5:
            st.success("Correct!")
        else:
            st.error("Incorrect.")
            st.info(f"Correct Rental Yield: {round(correct_yield, 2)}%")

elif question_type == "Price per Sqft":
    st.write("Calculate the price per square foot.")
    user_answer = st.number_input(
        "Enter price per sqft (INR)", min_value=0.0, step=100.0, key="answer_price_per_sqft"
    )

    if st.button("Submit Answer", key="submit_price_per_sqft"):
        correct_value = property_data["price"] / property_data["carpet_area_sqft"]

        if abs(user_answer - correct_value) < 200:
            st.success("Correct!")
        else:
            st.error("Incorrect.")
            st.info(f"Correct Price per Sqft: INR {round(correct_value, 2)}")

elif question_type == "Legal Risk":
    st.write("Is this property legally safe to invest in? (Yes/No)")
    user_answer = st.text_input("Enter Yes or No", key="answer_legal_risk").strip().lower()

    if st.button("Submit Answer", key="submit_legal_risk"):
        correct = "yes" if property_data["legal_status"] == "RERA Approved" else "no"

        if user_answer == correct:
            st.success("Correct!")
        else:
            st.error("Incorrect.")
            st.info(f"Correct Answer: {correct.capitalize()}")

elif question_type == "Investment Decision":
    st.write("Is this property a good rental investment? Explain briefly.")
    user_answer = st.text_area("Your Explanation", key="answer_investment_decision")

    if st.button("Submit Answer", key="submit_investment_decision"):
        if user_answer.strip() == "":
            st.warning("Please enter your explanation.")
        else:
            with st.spinner("AI Tutor is evaluating..."):
                context = retrieve_context(query=user_answer, index=index, chunks=chunks)
                result = evaluate_answer(property_data, user_answer, context)

            st.subheader("AI Evaluation")
            st.write(result)
