from src.common.llm import LLMClient


def main() -> None:
    client = LLMClient()
    response = client.run_prompt(
        [
            {
                "role": "user",
                "content": "What is the capital of France?",
            }
        ]
    )
    print(response)


if __name__ == "__main__":
    main()
