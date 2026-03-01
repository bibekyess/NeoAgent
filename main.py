from openai import OpenAI
from dotenv import load_dotenv
import os
from neocrew.tools import weather_tool_schema, get_temperature
from neocrew.agent import NeoAgent

load_dotenv()


# client = OpenAI(
#             base_url="https://openrouter.ai/api/v1",
#             api_key=os.getenv("OPEN_ROUTER_API_KEY", "")
#         )

# Rate limitations occur in these free models so just comment out and run other one if one have some limitations error
# default_model="arcee-ai/trinity-large-preview:free"
# default_model="z-ai/glm-4.5-air:free"
default_model="stepfun/step-3.5-flash:free"

base_url = os.getenv("ONPREMISE_VLLM_URL", "https://openrouter.ai/api/v1")
model= os.getenv("ONPREMISE_VLLM_MODEL", default_model)
api_key=os.getenv("OPEN_ROUTER_API_KEY", "")

client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )

# query = "What is the temperature in Seoul right now?"
query = "What is the stock price of apple right now?"

messages = [{ "role": "user", "content": query }]

completion = client.chat.completions.create(
    model=model,
    messages=messages,
    tools = [ weather_tool_schema ]
)

# print(completion.choices)
# """
# [Choice(finish_reason='stop', index=0, logprobs=None, message=ChatCompletionMessage(content="I am GLM, a large language model developed by Zhipu AI. I'm designed to understand and generate human-like text to assist with various tasks, answer questions, and have conversations. \n\nI've been trained on diverse data to help provide information, generate content, and engage in helpful dialogue while maintaining appropriate boundaries. I don't store your personal data.\n\nIs there something specific I can help you with today?", refusal=None, role='assistant', annotations=None, audio=None, function_call=None, tool_calls=None, reasoning='\nLet me think about how to respond to the user\'s question "Who are you?" This is a fundamental question about my identity and purpose.\n\nFirst, I should establish who I am - an AI assistant created by Zhipu AI. But I need to go beyond just stating that. I should explain what that means in practical terms - that I\'m a GLM language model designed to understand and generate human-like text.\n\nI should outline my core capabilities: answering questions, providing information, assisting with various text-based tasks, and engaging in helpful conversations. It\'s important to emphasize that I don\'t store personal data, which addresses privacy concerns users might have.\n\nThe response should be friendly and approachable, while maintaining professionalism. I should also express openness to the user\'s questions, showing that I\'m here to help with any topic they\'re interested in.\n\nI\'ll structure my response to be clear and comprehensive, covering my identity, purpose, capabilities, and privacy protections, while ending with an invitation for the user to ask whatever they need help with.', reasoning_details=[{'format': 'unknown', 'index': 0, 'type': 'reasoning.text', 'text': '\nLet me think about how to respond to the user\'s question "Who are you?" This is a fundamental question about my identity and purpose.\n\nFirst, I should establish who I am - an AI assistant created by Zhipu AI. But I need to go beyond just stating that. I should explain what that means in practical terms - that I\'m a GLM language model designed to understand and generate human-like text.\n\nI should outline my core capabilities: answering questions, providing information, assisting with various text-based tasks, and engaging in helpful conversations. It\'s important to emphasize that I don\'t store personal data, which addresses privacy concerns users might have.\n\nThe response should be friendly and approachable, while maintaining professionalism. I should also express openness to the user\'s questions, showing that I\'m here to help with any topic they\'re interested in.\n\nI\'ll structure my response to be clear and comprehensive, covering my identity, purpose, capabilities, and privacy protections, while ending with an invitation for the user to ask whatever they need help with.'}]), native_finish_reason='stop')]
# """

print(completion.choices[0].message.content)


personal_agent = NeoAgent(
    client = client,
    model=model,
    system="You are a helpful assistant developed by NeoALI",
    tools = [weather_tool_schema]
)


response = personal_agent(query)

print(f'Messages Logs: {personal_agent.messages}')
print('-------------------------------')
print(f'Jarvis Agent: {response}')
