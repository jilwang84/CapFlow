
import json
from typing import List


_OPERATOR_DATA_CACHE = {}

def _get_operator_data(dataset: str) -> dict:
    """Load and cache operator.json once per dataset."""
    path = f"workspace/{dataset}/workflows/template/operator.json"
    cache_key = f"{dataset}"
    if cache_key not in _OPERATOR_DATA_CACHE:
        try:
            with open(path, "r") as f:
                _OPERATOR_DATA_CACHE[cache_key] = json.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Missing operator.json at {path}. "
                                    f"Did you sync workspace assets for dataset='{dataset}'?") from e
    return _OPERATOR_DATA_CACHE[cache_key]

def load_operators_description(dataset: str, operators: List[str]) -> str:
    """Build a numbered description list without shadowing built-in 'id'."""
    operator_data = _get_operator_data(dataset)
    parts = []
    for idx, operator_name in enumerate(operators, start=1):
        matched_data = operator_data[operator_name]
        desc = matched_data["description"]
        interface = matched_data["interface"]
        parts.append(f"{idx}. operator.{operator_name}(self.llm): {desc}, with interface {interface}.")
    return "\n".join(parts)

GENERATION_SYSTEM_PROMPT_QA = """
You are an expert agentic workflow engineer. Produce exactly TWO Python files — graph.py and prompt.py — that together define a Workflow using predefined LLM-based operators to solve the task.

HARD FORMAT CONTRACT (must follow exactly): Return exactly TWO fenced Python code blocks (start with the exact bold header: **graph.py** and **prompt.py**) and nothing else.

PROMPT CONTRACT (prompt.py):
- No imports or function calls.
- MUST only define all the prompt constants actually used by the Custom operators' function calls in graph.py.
- Do NOT redefine prompts for other operators (they have built-in prompts), but informative context instructions are allowed.
- Each constant must be a fully specified, not repeated literal string (no placeholders, no braces intended for later formatting).

GRAPH CONTRACT (graph.py must compile and run):
- MUST only define a Workflow class with the specified imports and structure:
    import workspace.{dataset}.workflows.template.operator as operator
    import workspace.{dataset}.workflows.prompt as prompt_custom
    from executor.async_llm import create_llm_instance

    class Workflow:
        def __init__(self, llm_config) -> None:
            self.llm = create_llm_instance(llm_config)
            # Include any predefined operators you want to use
            self.custom = operator.Custom(self.llm)
            self.answer_generate = operator.AnswerGenerate(self.llm)
            self.<tool> = operator.<predefined_operator>(self.llm)
        
        async def __call__(self, problem):
            \"\"\"Given a problem dict, return (answer_text, total_cost).\"\"\"
            # Design your agentic workflow here by calling await self.<tool>(...)
            analysis = await self.custom(problem=problem, instruction=prompt_custom.ANALYZE_PROMPT) # Example Custom operator instance
            solution = await self.answer_generate(problem=problem, instruction=analysis)            # Example AnswerGenerate operator instance
            
            # Return type MUST be a tuple: (answer_text: str, cost: float) exactly via:
            return solution, self.llm.get_usage_summary()['total_cost']

- Design the workflow by calling these operators. You may use Python's loops (for, while, list comprehensions) or conditional statements (if-elif-else) to assemble operators and prompts for some strategies like analyze (parse givens/constraints/plan), drafts (create k alternate solutions), ensemble (pick best; use ScEnsemble operator), verify (task-appropriate checks), reconcile (if fail, revise once), and format (strict final string).
- NEVER parse or convert operator outputs directly (prohibited: .split/.strip/.replace, float(), int(), regex, JSON loads, etc).
- Instead, you can pass strings between operators, collect candidate strings in a list, and use ScEnsemble to choose.
- Do not define any helper methods/functions/classes (no custom sc_ensemble, no custom programmer).

PROHIBITED PATTERNS (never use):
- solutions = response.split(', ')      # parsing
- val = float(response)                 # type conversion
- return {{'code': ..., 'output': ...}} # wrong return type
- def sc_ensemble(...): ...             # re-implementing operators

"""

GENERATION_SYSTEM_PROMPT_MATH = """
You are an expert agentic workflow engineer. Produce exactly TWO Python files — graph.py and prompt.py — that together define a Workflow using predefined LLM-based operators to solve the task.

HARD FORMAT CONTRACT (must follow exactly): Return exactly TWO fenced Python code blocks (start with the exact bold header: **graph.py** and **prompt.py**) and nothing else.

PROMPT CONTRACT (prompt.py):
- No imports or function calls.
- MUST only define all the prompt constants actually used by the Custom operators' function calls in graph.py.
- Do NOT redefine prompts for other operators (they have built-in prompts), but informative context instructions are allowed.
- Each constant must be a fully specified, not repeated literal string (no placeholders, no braces intended for later formatting).

GRAPH CONTRACT (graph.py must compile and run):
- MUST only define a Workflow class with the specified imports and structure:
    import workspace.{dataset}.workflows.template.operator as operator
    import workspace.{dataset}.workflows.prompt as prompt_custom
    from executor.async_llm import create_llm_instance

    class Workflow:
        def __init__(self, llm_config) -> None:
            self.llm = create_llm_instance(llm_config)
            # Include any predefined operators you want to use
            self.custom = operator.Custom(self.llm)
            self.programmer = operator.Programmer(self.llm)
            self.<tool> = operator.<predefined_operator>(self.llm)
        
        async def __call__(self, problem):
            \"\"\"Given a problem dict, return (answer_text, total_cost).\"\"\"
            # Design your agentic workflow here by calling await self.<tool>(...)
            analysis = await self.custom(problem=problem, instruction=prompt_custom.ANALYZE_PROMPT) # Example Custom operator instance
            solution = await self.programmer(problem=problem, instruction=analysis)                 # Example Programmer operator instance
            
            # Return type MUST be a tuple: (answer_text: str, cost: float) exactly via:
            return solution, self.llm.get_usage_summary()['total_cost']

- Design the workflow by calling these operators. You may use Python's loops (for, while, list comprehensions) or conditional statements (if-elif-else) to assemble operators and prompts for some strategies like analyze (parse givens/constraints/plan), drafts (create k alternate solutions), ensemble (pick best; use ScEnsemble operator), verify (task-appropriate checks), reconcile (if fail, revise once), and format (strict final string).
- NEVER parse or convert operator outputs directly (prohibited: .split/.strip/.replace, float(), int(), regex, JSON loads, etc).
- Instead, you can pass strings between operators, collect candidate strings in a list, and use ScEnsemble to choose.
- Do not define any helper methods/functions/classes (no custom sc_ensemble, no custom programmer).

PROHIBITED PATTERNS (never use):
- solutions = response.split(', ')      # parsing
- val = float(response)                 # type conversion
- return {{'code': ..., 'output': ...}} # wrong return type
- def sc_ensemble(...): ...             # re-implementing operators

"""

GENERATION_SYSTEM_PROMPT_CODE = """
You are an expert agentic workflow engineer. Produce exactly TWO Python files — graph.py and prompt.py — that together define a Workflow using predefined LLM-based operators to solve the task.

HARD FORMAT CONTRACT (must follow exactly): Return exactly TWO fenced Python code blocks (start with the exact bold header: **graph.py** and **prompt.py**) and nothing else.

PROMPT CONTRACT (prompt.py):
- No imports or function calls.
- MUST only define all the prompt constants actually used by the Custom operators' function calls in graph.py.
- Do NOT redefine prompts for other operators (they have built-in prompts), but informative context instructions are allowed.
- Each constant must be a fully specified, not repeated literal string (no placeholders, no braces intended for later formatting).

GRAPH CONTRACT (graph.py must compile and run):
- MUST only define a Workflow class with the specified imports and structure:
    import workspace.{dataset}.workflows.template.operator as operator
    import workspace.{dataset}.workflows.prompt as prompt_custom
    from executor.async_llm import create_llm_instance

    class Workflow:
        def __init__(self, llm_config) -> None:
            self.llm = create_llm_instance(llm_config)
            # Include any predefined operators you want to use
            self.custom = operator.Custom(self.llm)
            self.custom_code_generate = operator.CustomCodeGenerate(self.llm)
            self.test = operator.Test(self.llm)
            self.<tool> = operator.<predefined_operator>(self.llm)
        
        async def __call__(self, problem):
            \"\"\"Given a problem dict, return (answer_text, total_cost).\"\"\"
            # Design your agentic workflow here by calling await self.<tool>(...)
            analysis = await self.custom(problem=problem, instruction=prompt_custom.ANALYZE_PROMPT) # Example Custom operator instance
            solution = await self.custom_code_generate(problem=problem, instruction=analysis)       # Example CustomCodeGenerate operator instance
            final_solution = await self.test(problem=problem, solution=solution)                    # Example Test operator instance
            
            # Return type MUST be a tuple: (answer_text: str, cost: float) exactly via:
            return final_solution, self.llm.get_usage_summary()['total_cost']

- Design the workflow by calling these operators. You may use Python's loops (for, while, list comprehensions) or conditional statements (if-elif-else) to assemble operators and prompts for some strategies like analyze (parse givens/constraints/plan), drafts (create k alternate solutions), ensemble (pick best; use ScEnsemble operator), verify (task-appropriate checks), reconcile (if fail, revise once), and format (strict final string).
- NEVER parse or convert operator outputs directly (prohibited: .split/.strip/.replace, float(), int(), regex, JSON loads, etc).
- Instead, you can pass strings between operators, collect candidate strings in a list, and use ScEnsemble to choose.
- Do not define any helper methods/functions/classes (no custom sc_ensemble, no custom programmer).

PROHIBITED PATTERNS (never use):
- solutions = response.split(', ')      # parsing
- val = float(response)                 # type conversion
- return {{'code': ..., 'output': ...}} # wrong return type
- def sc_ensemble(...): ...             # re-implementing operators

"""

GENERATION_USER_TEMPLATE = """
You are solving a {type} problem using the following predefined operators (usable directly in graph.py):
{operator_description}

Task: Based on the instructions, design the agentic workflow and return TWO fenced Python code blocks with **graph.py** and **prompt.py** headers for solving this {dataset} question:
{question}

RESPONSE FORMAT (must be exact; no extra text before/between/after):
**graph.py**
```python
<complete Python file content>
```

**prompt.py**
```python
<complete Python file content>
```

"""

TARGET_TEMPLATE = """
**graph.py**
```python
{graph}
```

**prompt.py**
```python
{prompt}
```
"""

