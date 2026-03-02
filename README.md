NeoAgent: NeoALI in house AI Agentic Framework


This is a simple experimentation repository to intialize an agent and then execute custom functions. We try to use the commercially hosted slms.

The goal is to make an easy to use agentic framework, that can be easily packaged and deployed later for ondevice usecases.


In this project, I add some precommit  and commit-msg hooks:
pre-commit hook → protects code quality
commit-msg hook → protects history quality

pre-commit install for file chcks (this is same as 'pre-commit install --hook-type pre-commit')
pre-commit install --hook-type commit-msg for message checks 

git commit -m "feat: implement core abstractions" -m "- LLM providers and tool systems
- Memory and agent orchestration"