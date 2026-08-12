# ==========================================================
# OpenRouter Connection Diagnostic Test
# ==========================================================

import sys
import os

print("=" * 60)
print("OPENROUTER CONNECTION TEST")
print("=" * 60)

# ----------------------------------------------------------
# Project root
# ----------------------------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

sys.path.append(PROJECT_ROOT)

print("\n[1] Project root:")
print(PROJECT_ROOT)

# ----------------------------------------------------------
# Import OpenAI
# ----------------------------------------------------------

try:

    from openai import OpenAI

    print("\n[2] OpenAI package:")
    print("SUCCESS")

except Exception as e:

    print("\n[2] OpenAI package:")
    print("FAILED")
    print(e)

    sys.exit()

# ----------------------------------------------------------
# Import API key
# ----------------------------------------------------------

try:

    from config.config import OPENROUTER_API_KEY

    print("\n[3] Config:")
    print("SUCCESS")

except Exception as e:

    print("\n[3] Config:")
    print("FAILED")
    print(e)

    sys.exit()

# ----------------------------------------------------------
# Check API key
# ----------------------------------------------------------

if not OPENROUTER_API_KEY:

    print("\n[4] API Key:")
    print("FAILED - API key is empty")

    sys.exit()

if OPENROUTER_API_KEY == "PASTE_YOUR_OPENROUTER_API_KEY_HERE":

    print("\n[4] API Key:")
    print("FAILED - You have not replaced the placeholder")

    sys.exit()

print("\n[4] API Key:")
print("SUCCESS")
print("Key detected.")

# ----------------------------------------------------------
# Create OpenRouter client
# ----------------------------------------------------------

try:

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY
    )

    print("\n[5] OpenRouter Client:")
    print("SUCCESS")

except Exception as e:

    print("\n[5] OpenRouter Client:")
    print("FAILED")
    print(e)

    sys.exit()

# ----------------------------------------------------------
# Send request
# ----------------------------------------------------------

print("\n[6] Sending request to OpenRouter...")
print("Please wait...\n")

try:

    response = client.chat.completions.create(

        model="openrouter/free",

        messages=[
            {
                "role": "user",
                "content": (
                    "You are testing a forest fire safety "
                    "system. Give one short sentence "
                    "about what a person should do when "
                    "fire is detected."
                )
            }
        ]

    )

    print("=" * 60)
    print("OPENROUTER RESPONSE")
    print("=" * 60)

    print(response.choices[0].message.content)

    print("\n" + "=" * 60)
    print("OPENROUTER TEST SUCCESSFUL")
    print("=" * 60)

except Exception as e:

    print("=" * 60)
    print("OPENROUTER REQUEST FAILED")
    print("=" * 60)

    print(type(e).__name__)
    print(e)

    print("=" * 60)