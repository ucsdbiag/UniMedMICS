import json
import os
import glob
import random
from typing import Dict, List, Any, Optional, Iterator


class IntraDatasetSupportQueryPairs:
    """
    Build intra-dataset support-query pairings with randomized support sets and prompts.

    Inputs:
        dataset_name: key in dataset_info.json
        num_support: number of support images per query
        samplings_per_query: number of distinct support sets per query
        seed: optional seed for reproducibility

    Each pairing entry contains:
        - query_path: str
        - support_sets: List[List[str]] (samplings_per_query x num_support)
        - prompts: List[Dict[str, str]] (samplings_per_query prompt dicts)
        - metadata: modality, classes, prompt_templates
    """

    def __init__(
        self,
        dataset_name: str,
        num_support: int,
        samplings_per_query: int,
        dataset_info_path: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.num_support = int(num_support)
        self.samplings_per_query = int(samplings_per_query)
        self.seed = seed

        if dataset_info_path is None:
            dataset_info_path = os.path.join(
                os.path.dirname(__file__),
                "dataset_info.json"
            )
        self.dataset_info_path = dataset_info_path

        self._rng = random.Random(seed)
        self._load_dataset_info()
        self._collect_npz_files()
        self._build_pairings()

    def _load_dataset_info(self) -> None:
        if not os.path.exists(self.dataset_info_path):
            raise FileNotFoundError(f"dataset_info.json not found at {self.dataset_info_path}")
        with open(self.dataset_info_path, "r") as f:
            info = json.load(f)
        if self.dataset_name not in info:
            raise KeyError(f"Dataset {self.dataset_name} not found in dataset_info.json")
        ds = info[self.dataset_name]
        self.data_path = ds.get("path")
        if not self.data_path:
            raise ValueError(f"No path defined for dataset {self.dataset_name}")
        self.modality = ds.get("modality", "")
        self.classes = ds.get("classes", {})
        self.prompt_templates = ds.get("prompt_templates", [])
        if not self.prompt_templates:
            raise ValueError(f"No prompt_templates defined for dataset {self.dataset_name}")

    def _collect_npz_files(self) -> None:
        self.file_paths = sorted(glob.glob(os.path.join(self.data_path, "*.npz")))
        if not self.file_paths:
            raise FileNotFoundError(f"No .npz files found in {self.data_path}")
        if self.num_support < 1 or self.num_support > len(self.file_paths):
            raise ValueError(f"num_support must be >= 1 and <= {len(self.file_paths)}")
        if self.samplings_per_query < 1:
            raise ValueError("num_support must be >= 1")
        if self.samplings_per_query < 1:
            raise ValueError("samplings_per_query must be >= 1")
        if self.num_support >= len(self.file_paths):
            raise ValueError(
                f"num_support ({self.num_support}) must be less than number of images ({len(self.file_paths)})"
            )

    def _random_prompt_dict(self) -> Dict[str, str]:
        template = self.prompt_templates[0]
        # template = self._rng.choice(self.prompt_templates)
        return {str(k): template.format(v) for k, v in self.classes.items()}

    def _build_pairings(self) -> None:
        self.pairings: List[Dict[str, Any]] = []
        for query_path in self.file_paths:
            candidates = [p for p in self.file_paths if p != query_path]
            support_sets: List[List[str]] = []
            prompts: List[Dict[str, str]] = []
            for _ in range(self.samplings_per_query):
                support = self._rng.sample(candidates, self.num_support)
                support_sets.append(support)
                prompts.append(self._random_prompt_dict())
            entry = {
                "query_path": query_path,
                "support_sets": support_sets,
                "prompts": prompts,
                "metadata": {
                    "dataset_name": self.dataset_name,
                    "modality": self.modality,
                    "classes": self.classes,
                    "prompt_templates": self.prompt_templates,
                },
            }
            self.pairings.append(entry)

    def __len__(self) -> int:
        return len(self.pairings)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.pairings[idx]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self.pairings)

    def get_pairings(self) -> List[Dict[str, Any]]:
        return self.pairings



class CrossDatasetSupportQueryPairs:
    """
    Build cross-dataset query-support pairings with randomized support sets and prompts.
    
    Inputs:
        query_dataset_name: key in dataset_info.json
        support_dataset_name: key in dataset_info.json
        num_support: number of support images per query
        samplings_per_query: number of distinct support sets per query
        seed: optional seed for reproducibility

    Each pairing entry contains:
        - query_path: str
        - support_sets: List[List[str]] (samplings_per_query x num_support)
        - prompts: List[Dict[str, str]] (samplings_per_query prompt dicts)
        - metadata_query: modality, classes, prompt_templates of query dataset
        - metadata_support: modality, classes, prompt_templates of support dataset
    """
    
    def __init__(
        self,
        query_dataset_name: str,
        support_dataset_name: str,
        num_support: int,
        samplings_per_query: int,
        seed: Optional[int] = None,
    ) -> None:
        self.query_dataset_name = query_dataset_name
        self.support_dataset_name = support_dataset_name
        self.num_support = int(num_support)
        self.samplings_per_query = int(samplings_per_query)
        self.seed = seed
        
        self.dataset_info_path = os.path.join(os.path.dirname(__file__), "dataset_info.json")

        self._rng = random.Random(seed)
        self._load_dataset_info()
        self._collect_npz_files()
        self._build_pairings()

    def _load_dataset_info(self) -> None:
        if not os.path.exists(self.dataset_info_path):
            raise FileNotFoundError(f"dataset_info.json not found at {self.dataset_info_path}")
        with open(self.dataset_info_path, "r") as f:
            info = json.load(f)
        if self.query_dataset_name not in info:
            raise KeyError(f"Dataset {self.query_dataset_name} not found in dataset_info.json")
        if self.support_dataset_name not in info:
            raise KeyError(f"Dataset {self.support_dataset_name} not found in dataset_info.json")
        ds_query = info[self.query_dataset_name]
        ds_support = info[self.support_dataset_name]
        self.query_dataset_path = ds_query.get("path")
        self.support_dataset_path = ds_support.get("path")
        if not self.query_dataset_path:
            raise ValueError(f"No path defined for dataset {self.query_dataset_name}")
        if not self.support_dataset_path:
            raise ValueError(f"No path defined for dataset {self.support_dataset_name}")
        self.query_modality = ds_query.get("modality")
        self.support_modality = ds_support.get("modality")
        self.query_classes = ds_query.get("classes")
        self.support_classes = ds_support.get("classes")
        self.query_prompt_templates = ds_query.get("prompt_templates")
        self.support_prompt_templates = ds_support.get("prompt_templates")
        if not self.query_prompt_templates:
            raise ValueError(f"No prompt_templates defined for dataset {self.query_dataset_name}")
        if not self.support_prompt_templates:
            raise ValueError(f"No prompt_templates defined for dataset {self.support_dataset_name}")
        
        # filter common classes between query and support datasets and construct a label mapping 
        common_classes = set(self.query_classes.values()) & set(self.support_classes.values())
        # Build reverse mappings (class_name -> label_idx)
        support_name_to_idx, query_name_to_idx = {v: k for k, v in self.support_classes.items()}, {v: k for k, v in self.query_classes.items()}
        # Create label mapping: {class_name: {support_label_idx: query_label_idx}}
        self.label_mapping = {class_name: [int(support_name_to_idx[class_name]), int(query_name_to_idx[class_name])] for class_name in common_classes}
    
    def _collect_npz_files(self) -> None:
        self.query_file_paths = glob.glob(os.path.join(self.query_dataset_path, "*.npz"))
        self.support_file_paths = glob.glob(os.path.join(self.support_dataset_path, "*.npz"))
        if not self.query_file_paths:
            raise FileNotFoundError(f"No .npz files found in {self.query_dataset_path}")
        if not self.support_file_paths:
            raise FileNotFoundError(f"No .npz files found in {self.support_dataset_path}")
        if self.num_support < 1 or self.num_support > len(self.support_file_paths):
            raise ValueError(f"num_support must be >= 1 and <= {len(self.support_file_paths)}")
        if self.samplings_per_query < 1:
            raise ValueError("samplings_per_query must be >= 1")
    
    def _random_prompt_dict(self) -> Dict[str, str]:
        template = self.query_prompt_templates[0]
        # template = self._rng.choice(self.query_prompt_templates)
        return {str(k): template.format(v) for k, v in self.query_classes.items()}
    
    def _build_pairings(self) -> None:
        self.pairings: List[Dict[str, Any]] = []
        for query_path in self.query_file_paths:
            candidates = [p for p in self.support_file_paths]
            support_sets: List[List[str]] = []
            prompts: List[Dict[str, str]] = []
            for _ in range(self.samplings_per_query):
                support = self._rng.sample(candidates, self.num_support)
                support_sets.append(support)
                prompts.append(self._random_prompt_dict())
            entry = {
                "query_path": query_path,
                "support_sets": support_sets,
                "prompts": prompts,
                "metadata_query": {
                    "dataset_name": self.query_dataset_name,
                    "modality": self.query_modality,
                    "classes": self.query_classes,
                    "prompt_templates": self.query_prompt_templates,
                },
                "metadata_support": {
                    "dataset_name": self.support_dataset_name,
                    "modality": self.support_modality,
                    "classes": self.support_classes,
                    "prompt_templates": self.support_prompt_templates,
                },
                "label_mapping": self.label_mapping,
            }
            self.pairings.append(entry)
            
    def __len__(self) -> int:
        return len(self.pairings)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.pairings[idx]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self.pairings)

    def get_pairings(self) -> List[Dict[str, Any]]:
        return self.pairings


#############################################################

if __name__ == "__main__":
    
    # pairs = IntraDatasetSupportQueryPairs(
    #     dataset_name="CHAOS_T1",
    #     num_support=2,
    #     samplings_per_query=3,
    #     seed=42,
    # )
    
    num_support = 2
    samplings_per_query = 3
    
    pairs = CrossDatasetSupportQueryPairs(
        query_dataset_name="BTCV",
        support_dataset_name="CHAOS_T1",
        num_support=num_support,
        samplings_per_query=samplings_per_query,
        seed=42,
    )

    print(f"Number of query images: {len(pairs)}")
    # for item in pairs:
    #     def describe_type(obj, depth=0, max_depth=4):
    #         if depth >= max_depth:
    #             return type(obj).__name__
    #         if isinstance(obj, list):
    #             if not obj:
    #                 return "list"
    #             return f"list[{describe_type(obj[0], depth + 1)}]"
    #         if isinstance(obj, tuple):
    #             if not obj:
    #                 return "tuple"
    #             return f"tuple[{describe_type(obj[0], depth + 1)}]"
    #         if isinstance(obj, dict):
    #             if not obj:
    #                 return "dict"
    #             k = next(iter(obj))
    #             return f"dict[{describe_type(k, depth + 1)} -> {describe_type(obj[k], depth + 1)}]"
    #         return type(obj).__name__

    #     for key, value in item.items():
    #         print(f"{key}: {describe_type(value)}")
            
    #     print('-' * 20)
        
        # for key, value in item.items():
        #     if 'metadata' not in key:
        #         print(f"{key}: {value}")
        #         print()
        
    common_classes_label_mapping = pairs.label_mapping
    
    for query_idx, pairing in enumerate(pairs):
        query_path = pairing['query_path']
        query_name = os.path.basename(query_path)
        metadata_query = pairing['metadata_query']
        metadata_support = pairing['metadata_support']
        
        print(f"Query {query_idx + 1}/{len(pairs)}: {query_name}")
        print(f"  Modalities: Support={metadata_support['modality']} | Query={metadata_query['modality']}")
        
        # Process each support set
        for sampling_idx, (support_set, prompts) in enumerate(zip(pairing['support_sets'], pairing['prompts'])):
            print(f"  Sampling {sampling_idx + 1}/{samplings_per_query}")
            for cc, mapping in common_classes_label_mapping.items():
                support_class_idx, query_class_idx = mapping[0], mapping[1]
                print(f"  Class: {cc} | label in Support: {support_class_idx} ---> label in Query: {query_class_idx}")
                text_prompt_current_class = prompts[str(query_class_idx)] # text prompt for the current class in the query
                print(f"  Text prompt: {text_prompt_current_class}")
            print('-' * 20)
        break