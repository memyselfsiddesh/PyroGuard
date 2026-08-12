# ==========================================================
# Test Evacuation AI
# ==========================================================

from src.genai.evacuation_ai import generate_guidelines


print("=" * 60)
print("FOREST FIRE EVACUATION AI TEST")
print("=" * 60)


# Simulated CNN confidence
confidence = 50


print("\nFire Detection Confidence:")
print(f"{confidence:.2f}%")


print("\nGenerating evacuation guidelines...")
print("Please wait...\n")


# Generate AI response
guidelines = generate_guidelines(confidence)


print("=" * 60)
print("AI EVACUATION GUIDELINES")
print("=" * 60)

print(guidelines)

print("\n" + "=" * 60)
print("GENAI TEST COMPLETED")
print("=" * 60)