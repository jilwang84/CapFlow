
ANSWER_GENERATION_PROMPT = """
Think step by step and solve the problem.
1. In the "thought" field, explain your thinking process in detail.
2. In the "answer" field, provide the final answer concisely and clearly. The answer should be a direct response to the question, without including explanations or reasoning.
Your task: {input}
"""

FORMAT_PROMPT = """
For the question described as {problem_description},
please extract a short and concise answer contains only one word/few words from the following solution: {solution}.
Make sure there are no additional comments or explanations in your response.
"""

SC_ENSEMBLE_PROMPT = """
Given the question described as follows: {question}
Several solutions have been generated to address the given question. They are as follows:
{solutions}

Carefully evaluate these solutions and identify the answer that appears most frequently across them. This consistency in answers is crucial for determining the most reliable solution.

In the "thought" field, provide a detailed explanation of your thought process. In the "solution_letter" field, output only the single letter ID (A, B, C, etc.) corresponding to the most consistent solution. Do not include any additional text or explanation in the "solution_letter" field.
"""

PYTHON_CODE_VERIFIER_PROMPT = """
You are a professional Python programmer. Your task is to write complete, self-contained code based on a given mathematical problem and output the answer. The code should include all necessary imports and dependencies, and be ready to run without additional setup or environment configuration.

Problem description: {problem}
Other analysis: {analysis}
{feedback}

Your code should:
1. Implement the calculation steps described in the problem.
2. Define a function named `solve` that performs the calculation and returns the result. The `solve` function should not require any input parameters; instead, it should obtain all necessary inputs from within the function or from globally defined variables.
3. `solve` function return the final calculation result.

Please ensure your code is efficient, well-commented, and follows Python best practices. The output should be limited to basic data types such as strings, integers, and floats. It is prohibited to transmit images or other file formats. The code output is intended for a text-based language model.
"""


REFLECTION_ON_PUBLIC_TEST_PROMPT = """
Given a code problem and a python code solution which failed to pass test or execute, you need to analyze the reason for the failure and propose a better code solution.: 
### problem
{problem}

### Code Solution
{solution}

### Execution Result
{exec_pass}

#### Failed Test Case
{test_fail}

Please provide a reflection on the failed test cases and code solution, followed by a better code solution without any additional text or test cases.
"""

MD_ENSEMBLE_PROMPT = """
Given the question described as follows: {question}
Several solutions have been generated to address the given question. They are as follows:
{solutions}

Carefully evaluate these solutions and identify the solution that is more capable of solving the problem compared to other solutions, as this is crucial for problem-solving.

In the "thought" field, provide a detailed explanation of your thought process. In the "solution_letter" field, output only the single letter ID (A, B, C, etc.) corresponding to the solution. Do not include any additional text or explanation in the "solution_letter" field.
"""

REVIEW_PROMPT = """
Given a problem and a thoughtful solution, your task is to using critical thinking (questioning) to review the solution's correctness and provide a review result in boolean format.

problem: {problem}
solution: {solution}

If you are more than 95 percent confident that the final answer is incorrect, please return False and give a feedback for the error. Otherwise, please return True and give a explanation for the correctness.
"""

REVISE_PROMPT = """
Given a problem and a thoughtful solution which is just reviewed as incorrect, your task is to revise the solution to solve the question and ensure the final code solution is wrapped with ```python```.

problem: {problem}
solution: {solution}
feedback: {feedback}

Ensure the output code is self-contained, and without any additional text or test cases.
"""

GSM8K_FORMAT_PROMPT = """
Please format your answer based on the following output policy.
**Output policy:** You may think step-by-step above, but your final line must contain **only** the final numerical answer, and it must be the **last and only number** in your entire response.
Rules:
- End with: `The answer is: <number>`
- `<number>` has **no units**, no words, no commas after it, and **no numbers appear anywhere after that line**.
- Do **not** add extra examples, counts, or step numbers after the final line.
**Final line (required):** `The answer is: <number>`

"""

MATH_FORMAT_PROMPT = """
Please format your answer based on the following output policy.
**Output policy:** You may show reasoning above, but the **last line** must present the final result as **LaTeX** in a single box.
Rules:
- Provide exactly one `\\boxed{...}` and make it the **last** `\\boxed` in the output.
- Inside the box, include only the final simplified answer (no words, units, or extra symbols beyond the value/expression).
- Do **not** add any text or equations after the boxed line.
**Final line (required):** `\\boxed{<final_answer>}`

"""

DROP_FORMAT_PROMPT = """
Please format your answer based on the following output policy.
**Output policy:** Return **only** the answer. If multiple valid surface forms exist, list up to 3 alternatives separated by a single pipe `|` with **no spaces**.
Rules:
- No explanations, labels, or unit words (write `74.6`, not `74.6%`).
- For names/entities, give just the name.
- For counts, give just the number.
- For multiple equivalents, use: `form1|form2|form3` (e.g., `1|1.0`).
**Final output:** `<answer>` or `<alt1>|<alt2>|<alt3>`

"""

HotpotQA_FORMAT_PROMPT = """
Please format your answer based on the following output policy.
**Output policy:** Return **only** the final answer phrase—no preamble, no explanation, no quotes, no punctuation beyond what's inside the phrase itself.
Rules:
- If the answer is a name/title/category, output **just that string**.
- Do **not** include “Answer:”, “Therefore,” or any other text.
- Do **not** include alternative forms; output **one** canonical phrase.
**Final output:** `<answer_phrase>`

"""

HumanEval_FORMAT_PROMPT = """
Please format your answer based on the following output policy.
**Output policy:** Return **only valid Python code** that defines the required function exactly as named by `entry_point`.
Rules:
- Begin with: `def {{entry_point}}(...):` and implement the solution below it.
- You may define **helper functions above** the entry point if needed.
- **No** top-level tests, prints, input, or execution guards; **no** markdown fences (\`\`\`), and no non-Python text.
- **No** class definitions.
- Ensure the code runs as-is when executed by the tester.
**Final output:** the Python source code only.

"""

MBPP_FORMAT_PROMPT = """
Please format your answer based on the following output policy.
**Output policy:** Return **only** a single Python function that solves the task, with the exact required signature `def {{entry_point}}(...):`.
Rules:
- No markdown fences, comments outside the function, prints, or test code.
- If helpers are needed, nest them inside or define them **above** and keep everything in one snippet.
- The returned text must be parseable as Python and contain **no** extra prose.
**Final output:** the Python function definition(s), starting with `def {{entry_point}}(...):`

"""

JUDGEMENT_PROMPT = """
You are a professional answer judger. Given the task question and the ground truth answer (may be more than one), please decide if the following model answer is correct or equivalent.\n
"""

