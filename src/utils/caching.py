"""Cache utility functions for preloading cache files into memory"""
import time
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional, Union
import logging
from collections import defaultdict
from safetytooling.data_models import LLMCache, LLMParams, Prompt, LLMResponse
from safetytooling.apis.batch_api import BatchInferenceAPI
from safetytooling.apis import InferenceAPI
import filelock

LOGGER = logging.getLogger(__name__)

def preload_cache(cache_manager, model_hash: str) -> Dict:
    """
    Pre-load all cache files for a given model into memory.
    
    Args:
        cache_manager: The cache manager instance to load files into
        model_hash: The model hash directory name
        
    Returns:
        Dict with statistics about the preload operation
    """
    cache_dir = cache_manager.cache_dir
    model_cache_dir = cache_dir / model_hash
    bin_files = sorted(model_cache_dir.glob("bin*.json"))
    
    print(f"Pre-loading {len(bin_files)} cache files from {model_cache_dir}")
    
    start_time = time.time()
    total_size = 0
    total_entries = 0
    
    for i, bin_file in enumerate(bin_files):
        file_size = bin_file.stat().st_size / (1024 * 1024)  # MB
        print(f"  Loading {bin_file.name} ({i+1}/{len(bin_files)}, {file_size:.1f}MB)...", end="", flush=True)
        
        # Load the file into memory
        with open(bin_file, 'r') as f:
            data = json.load(f)
        
        # Store in the cache manager's in-memory cache
        cache_manager.in_memory_cache[bin_file] = data
        total_size += file_size
        total_entries += len(data)
        
        print(f" Done ({len(data):,} entries)")
    
    elapsed = time.time() - start_time
    
    stats = {
        'files_loaded': len(bin_files),
        'total_entries': total_entries,
        'total_size_mb': total_size,
        'elapsed_seconds': elapsed
    }
    
    print(f"\nPre-loaded {total_entries:,} cache entries in {elapsed:.2f} seconds")
    print(f"Total size in memory: {total_size:.1f}MB ({total_size/1024:.2f}GB)")
    print(f"Files in cache_manager.in_memory_cache: {len(cache_manager.in_memory_cache)}")
    
    # Monkey patch to prevent reloading files that are already in memory
    from safetytooling.data_models import LLMCache
    import filelock
    
    def optimized_maybe_load_cache(prompt, params):
        cache_file, prompt_hash = cache_manager.get_cache_file(prompt, params)
        if not cache_file.exists():
            return None
        
        # Check if file is already in memory first
        if cache_file in cache_manager.in_memory_cache:
            # File is loaded, just check for the prompt (no file lock needed!)
            data = cache_manager.in_memory_cache[cache_file].get(prompt_hash, None)
            if data is None:
                # Prompt not in cache, but don't reload the file
                return None
            return LLMCache.model_validate_json(data)
        
        # Only acquire lock and load if truly not in memory
        LOGGER.info(f"Cache miss, loading from disk: {cache_file=}, {prompt_hash=}, {params}")
        with filelock.FileLock(str(cache_file) + ".lock"):
            # Double-check in case another thread loaded it
            if cache_file not in cache_manager.in_memory_cache:
                cache_manager.in_memory_cache[cache_file] = json.load(open(cache_file))
        
        data = cache_manager.in_memory_cache[cache_file].get(prompt_hash, None)
        return None if data is None else LLMCache.model_validate_json(data)
    
    cache_manager.maybe_load_cache = optimized_maybe_load_cache
    print("Applied optimization to prevent cache reloading")
    
    return stats


def bulk_save_cache(cache_manager, prompts: List[Prompt], params: LLMParams, responses: List[LLMResponse]):
    """
    Bulk save multiple cache entries efficiently by grouping them by bin file.
    
    Args:
        cache_manager: The cache manager instance
        prompts: List of prompts to save
        params: LLM parameters used for all prompts
        responses: List of responses corresponding to prompts
    """
    if not prompts or not responses:
        return
        
    print(f"Bulk saving {len(prompts)} cache entries...")
    start_time = time.time()
    
    # Group prompts/responses by their target cache file
    cache_groups = defaultdict(list)
    for prompt, response in zip(prompts, responses):
        if response is not None:
            cache_file, prompt_hash = cache_manager.get_cache_file(prompt, params)
            cache_groups[cache_file].append((prompt_hash, prompt, response))
    
    # Process each cache file once
    saved_count = 0
    for cache_file, entries in cache_groups.items():
        print(f"  Saving {len(entries)} entries to {cache_file.name}...", end="", flush=True)
        
        with filelock.FileLock(str(cache_file) + ".lock"):
            # Load existing cache data
            cache_data = {}
            if cache_file.exists():
                with open(cache_file, 'r') as f:
                    cache_data = json.load(f)
            
            # Add all new entries
            for prompt_hash, prompt, response in entries:
                new_cache_entry = LLMCache(prompt=prompt, params=params, responses=[response])
                cache_data[prompt_hash] = new_cache_entry.model_dump_json()
                saved_count += 1
            
            # Write once
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f)
                
        print(" Done")
        
        # Update in-memory cache if available
        if hasattr(cache_manager, 'in_memory_cache'):
            cache_manager.in_memory_cache[cache_file] = cache_data
    
    elapsed = time.time() - start_time
    print(f"Bulk saved {saved_count} cache entries in {elapsed:.2f} seconds")


def get_model_hash(model_id: str, **kwargs) -> str:
    """
    Compute the model hash the same way the cache manager does.
    This replicates the logic from LLMParams.model_hash()
    """
    # Create LLMParams to get the hash
    params = LLMParams(model=model_id, **kwargs)
    return params.model_hash()


class OptimizedBatchAPI:
    """
    Context manager that optimizes batch API for bulk operations.
    
    Usage:
        async with OptimizedBatchAPI(batch_api, model_id="claude-3-sonnet") as opt_api:
            # Use opt_api just like regular batch_api
            responses = await opt_api(model_id, prompts, **kwargs)
    """
    
    def __init__(self, batch_api: Union[BatchInferenceAPI, InferenceAPI], model_id: str, **model_kwargs):
        """
        Args:
            batch_api: The batch API instance to optimize
            model_id: The model ID that will be used
            **model_kwargs: Additional kwargs that will be passed to the model (for hash calculation)
        """
        self.batch_api = batch_api
        self.model_id = model_id
        self.model_kwargs = model_kwargs
        self.model_hash = None
        self.pending_saves = []
        self.original_save_cache = None
        
    def __enter__(self):
        # Only optimize if cache manager exists
        if self.batch_api.cache_manager is None:
            print("No cache manager found, skipping optimization")
            return self.batch_api
            
        # Compute model hash
        self.model_hash = get_model_hash(self.model_id, **self.model_kwargs)
        print(f"Optimizing cache for model {self.model_id} (hash: {self.model_hash})")
        
        # Preload cache
        print("Pre-loading cache files into memory...")
        stats = preload_cache(self.batch_api.cache_manager, self.model_hash)
        print(f"Cache pre-loading complete! {len(self.batch_api.cache_manager.in_memory_cache)} files in memory\n")
        
        # Replace save_cache with collector
        self.original_save_cache = self.batch_api.cache_manager.save_cache
        
        def collect_saves(prompt, params, responses):
            # Instead of saving, just collect the data
            self.pending_saves.append((prompt, params, responses[0] if responses else None))
        
        self.batch_api.cache_manager.save_cache = collect_saves
        print("Patched cache manager to use bulk saving")
        
        return self.batch_api
    
    async def __aenter__(self):
        return self.__enter__()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.batch_api.cache_manager is None:
            return
            
        # Restore original save_cache
        if self.original_save_cache:
            self.batch_api.cache_manager.save_cache = self.original_save_cache
        
        # Execute bulk save if there are pending saves
        if self.pending_saves:
            print(f"\nExecuting bulk save for {len(self.pending_saves)} cache entries...")
            # Group by params (should all be the same)
            prompts = []
            params = None
            responses = []
            for prompt, param, response in self.pending_saves:
                if response is not None:
                    prompts.append(prompt)
                    params = param  # They should all be the same
                    responses.append(response)
            
            if prompts:
                bulk_save_cache(self.batch_api.cache_manager, prompts, params, responses)
                
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)


def optimize_cache_for_model(api: Union[BatchInferenceAPI, InferenceAPI], model_id: str, **model_kwargs) -> OptimizedBatchAPI:
    """
    Create an optimized batch API context manager.
    
    Usage:
        with optimize_cache_for_model(batch_api, "claude-3-sonnet", max_tokens=10000) as opt_api:
            # Use opt_api for your operations
            
    Or with async:
        async with optimize_cache_for_model(batch_api, "claude-3-sonnet") as opt_api:
            responses = await opt_api(model_id, prompts, **kwargs)
    """
    return OptimizedBatchAPI(api, model_id, **model_kwargs)