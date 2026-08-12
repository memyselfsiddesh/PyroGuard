# ==========================================================
# Forest Fire Detection System
# GenAI Evacuation Guidelines using OpenRouter
# ==========================================================

import sys
import os

# ----------------------------------------------------------
# Add project root to Python path
# ----------------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.append(PROJECT_ROOT)


# ----------------------------------------------------------
# Import OpenAI-compatible client
# ----------------------------------------------------------

from openai import OpenAI

# Import OpenRouter API key
from config.config import OPENROUTER_API_KEY


# ==========================================================
# OpenRouter Client
# ==========================================================

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)


# ==========================================================
# Generate Evacuation Guidelines
# ==========================================================

def generate_guidelines(confidence):

    """
    Generate emergency evacuation guidelines
    using OpenRouter GenAI.

    Parameters:
        confidence : Fire detection confidence

    Returns:
        AI-generated evacuation guidelines
    """

    # ------------------------------------------------------
    # Prompt
    # ------------------------------------------------------

    prompt = f"""
You are an emergency fire safety assistant.

A fire detection system has detected a possible forest fire.

Detection confidence: {confidence:.2f}%

Generate concise and practical evacuation guidance.

Organize the response using exactly these sections:

1. IMMEDIATE ACTIONS
2. EVACUATION STEPS
3. SAFETY PRECAUTIONS
4. FIRST AID
5. EMERGENCY RESPONSE

Requirements:

- Use simple language.
- Give practical safety instructions.
- Prioritize human safety.
- Do not encourage people to approach or fight the fire.
- Tell people to move away from smoke and flames.
- Tell people to follow instructions from emergency authorities.
- Keep the response below 200 words.
- Do not invent specific emergency phone numbers.
"""

    # ------------------------------------------------------
    # Send Request
    # ------------------------------------------------------

    try:

        response = client.chat.completions.create(

            model="openrouter/free",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional emergency "
                        "safety assistant."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]

        )

        # --------------------------------------------------
        # Extract AI response
        # --------------------------------------------------

        answer = response.choices[0].message.content

        return answer

    # ------------------------------------------------------
    # Error Handling
    # ------------------------------------------------------

    except Exception as e:

        return (
            "Unable to generate AI evacuation guidelines.\n\n"
            f"Error: {e}"
        )