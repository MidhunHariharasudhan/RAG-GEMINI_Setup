from google import genai
import json

client = genai.Client(api_key="YOUAIzaSyBIWYGrhlFOAqXHC0YPlwQj8sKcTaNW0L4R_API_KEY")

instruction = "When StartButton is pressed, turn Motor ON. When released, turn Motor OFF."

response = client.models.generate_content(
    model="gemini-2.5-pro",
    contents=f"Convert this instruction into JSON logic for PLC: {instruction}"
)

print(response.text)
