from openai import OpenAI
import json
from neocrew.tools import get_temperature


class NeoAgent:
    def __init__(
        self, client: OpenAI, model: str, system: str = "", tools: list | None = None
    ) -> None:
        self.client: OpenAI = client
        self.model = model
        self.tools = tools if tools is not None else []
        self.messages: list = []
        if system:
            self.messages.append({"role": "system", "content": system})

    def __call__(self, message: str):
        if message:
            self.messages.append({"role": "user", "content": message})
            self.messages.append({"role": "user", "content": "/no_think"})
        final_assistant_content = self.execute()
        if final_assistant_content:
            self.messages.append(
                {"role": "assistant", "content": final_assistant_content}
            )
        return final_assistant_content

    def execute(self):
        while True:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.tools,
                tool_choice="auto",  # Let the model decide when to use tools
            )

            response_message = completion.choices[0].message

            if response_message.tool_calls:
                # In every step, we have to update the messages so that every steps is passed to llm at each iteration to make sure there is enough context
                self.messages.append(response_message)

                tool_outputs = []
                for tool_call in response_message.tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)

                    # Default is this message when function doesn't exist to call in the available sandbox
                    tool_output_content = f"Tool '{function_name}' not found."

                    if function_name in globals() and callable(
                        globals()[function_name]
                    ):
                        function_to_call = globals()[function_name]
                        executed_output = function_to_call(**function_args)
                        tool_output_content = str(executed_output)

                    tool_outputs.append(
                        {
                            # TODO Very strange, how does the llm know to generate the unique id for each tool call decision??
                            "tool_call_id": tool_call.id,
                            "role": "tool",
                            "name": function_name,
                            "content": tool_output_content,
                        }
                    )

                self.messages.extend(tool_outputs)
                continue

            # print(f'Returning: {response_message}')
            return response_message.content
