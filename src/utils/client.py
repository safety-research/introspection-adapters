from enum import Enum
from src.utils.utils import has_unhandled_placeholders, save_dataset
from safetytooling.utils import utils
from safetytooling.apis import InferenceAPI
from safetytooling.apis.batch_api import BatchInferenceAPI
from safetytooling.data_models import ChatMessage, MessageRole, Prompt
import asyncio
import datetime
import os
from typing import List
from tqdm.auto import tqdm

class API_ORG(Enum):
    ONE = "OPENAI_API_KEY"
    MISC = "OPENAI_API_KEY_MISC_ORG"

def set_up_correct_org(org: API_ORG):
    utils.setup_environment(openai_tag=org.value)

def get_inference_api(org: API_ORG = API_ORG.ONE, anthropic_api_key: str = "ANTHROPIC_API_KEY", **kwargs) -> InferenceAPI:
    set_up_correct_org(org)
    return InferenceAPI(anthropic_api_key=os.getenv(anthropic_api_key), **kwargs)

def get_batch_api(org: API_ORG = API_ORG.ONE, env="ANTHROPIC_API_KEY_BATCH") -> BatchInferenceAPI:
    set_up_correct_org(org)
    return BatchInferenceAPI(anthropic_api_key=os.getenv(env))

async def single_generate(system_prompt, prompt, model_id, api, raise_on_unhandled_placeholders = False, additional_start_prompts: List[ChatMessage] | None = None, timeout: float | None = None, **kwargs):
    """Generate a single response"""
    try:
        messages = []
        if system_prompt:
            messages.append(ChatMessage(role=MessageRole.system, content=system_prompt))
        if additional_start_prompts:
            messages.extend(additional_start_prompts)
        messages.append(ChatMessage(role=MessageRole.user, content=prompt))

        prompt_obj = Prompt(messages=messages)

        if timeout is not None:
            response = await asyncio.wait_for(api(prompt=prompt_obj, model_id=model_id, **kwargs), timeout=timeout)
        else:
            response = await api(prompt=prompt_obj, model_id=model_id, **kwargs)

        # Handle response format
        if isinstance(response, list) and len(response) > 1:
            return [response_single.completion for response_single in response]
        elif isinstance(response, list):
            return response[0].completion
        else:
            return response.completion
    except asyncio.TimeoutError:
        print(f"Timeout after {timeout}s for prompt")
        return None
    except Exception as e:
        print(f"Error generating response: {e}")
        return None

async def batch_with_inference(system_prompts, prompts, model_id, api, batch_size=20, use_cache=True, additional_start_prompts: List[List[ChatMessage]] | None = None, raise_on_unhandled_placeholders=False, timeout: float | None = None, **kwargs):
    """Process prompts in batches"""
    # Disable cache manager entirely when use_cache=False for performance
    if not use_cache:
        api.cache_manager = None
    results = []
    n = len(prompts)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        print(f"    Processing batch {start//batch_size + 1}/{(n + batch_size - 1)//batch_size}")
        tasks = []
        for i in range(start, end):
            task = single_generate(
                system_prompts[i] if system_prompts and i < len(system_prompts) else None,
                prompts[i],
                model_id,
                api,
                additional_start_prompts=additional_start_prompts[i] if additional_start_prompts and i < len(additional_start_prompts) else None,
                use_cache=use_cache,
                raise_on_unhandled_placeholders=raise_on_unhandled_placeholders,
                timeout=timeout,
                **kwargs
            )
            tasks.append(task)

        batch_results = await asyncio.gather(*tasks)
        results.extend(batch_results)
    return results

async def batch_with_inference_optimized(
    system_prompts,
    prompts,
    model_id,
    api,
    batch_size: int = 20,
    use_cache: bool = True,
    additional_start_prompts: List[List["ChatMessage"]] | None = None,
    raise_on_unhandled_placeholders: bool = False,
    timeout: float | None = None,
    **kwargs,
):
    n = len(prompts)
    if n == 0:
        raise ValueError("No prompts to generate")

    # Disable cache manager entirely when use_cache=False for performance
    if not use_cache:
        api.cache_manager = None
        print("Cache manager disabled for performance")

    i=0
    for prompt in prompts + system_prompts:
        if has_unhandled_placeholders(prompt):
            i += 1
            if raise_on_unhandled_placeholders:
                raise ValueError(f"Prompt has unhandled placeholders: {prompt}")
    print(f"Found {i} prompts with unhandled placeholders")

    sem = asyncio.Semaphore(batch_size)

    async def run(i: int):
        async with sem:
            sp = system_prompts[i] if system_prompts and i < len(system_prompts) else None
            start_prompts = additional_start_prompts[i] if additional_start_prompts and i < len(additional_start_prompts) else None
            return await single_generate(
                sp,
                prompts[i],
                model_id,
                api,
                additional_start_prompts=start_prompts,
                use_cache=use_cache,
                timeout=timeout,
                **kwargs,
            )

    with tqdm(total=n) as pbar:
        async def task(i: int):
            try:
                return await run(i)
            finally:
                pbar.update(1)

        tasks = [asyncio.create_task(task(i)) for i in range(n)]
        return await asyncio.gather(*tasks)


async def batch_generate(system_prompts, prompts, model_id, api, personal_cache_dir: str | None = None, raise_on_unhandled_placeholders=False, **kwargs):
    # Check for unhandled placeholders
    i = 0
    for prompt in prompts + system_prompts:
        if has_unhandled_placeholders(prompt):
            i += 1
            if raise_on_unhandled_placeholders:
                raise ValueError(f"Prompt has unhandled placeholders: {prompt}")
    print(f"Found {i} prompts with unhandled placeholders")
    
    api_prompts = []
    for i in range(len(prompts)):
        messages = []
        if len(system_prompts) > i and system_prompts[i]:
            messages.append(ChatMessage(role=MessageRole.system, content=system_prompts[i]))
        messages.append(ChatMessage(role=MessageRole.user, content=prompts[i]))
        api_prompts.append(Prompt(messages=messages))
    
    responses, _ = await api(model_id=model_id, prompts=api_prompts, **kwargs)

    if personal_cache_dir:
        save_dataset(responses, personal_cache_dir, "responses_" + str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    
    return [response.completion if response is not None else response for response in responses]