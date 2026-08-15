from google import genai
from google.genai import types
from search_tool import search_similar_sarees

class FashionAgent:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-3.5-flash"
        self.last_results = None

        def search_sarees_tool(query_image_path: str) -> list[dict]:
            """search the vector catalogue for visually similar sarees."""
            self.last_results = search_similar_sarees(query_image_path, top_k=5)
            return self.last_results

        self.tools = [search_sarees_tool]
        self.config = types.GenerateContentConfig(
            system_instruction=(
                "you are an assistant for a saree catalogue. "
                "when a user asks to find, match, or search for similar sarees and an image is provided, "
                "call search_sarees_tool. "
                "if no image is available, ask them to upload one. "
                "keep your final text response brief since the images will be rendered in the ui automatically."
            ),
            tools=self.tools,
            temperature=0.0
        )

    def process_message(self, user_text: str, history: list, image_path: str = None):
        self.last_results = None
        chat = self.client.chats.create(
            model=self.model_name,
            config=self.config
        )

        prompt = user_text
        if image_path:
            prompt += f" [system context: query image path is '{image_path}']"

        response = chat.send_message(prompt)

        reply_text = response.text or "Here are the closest matches from the catalogue:"
        results = self.last_results

        return reply_text, results