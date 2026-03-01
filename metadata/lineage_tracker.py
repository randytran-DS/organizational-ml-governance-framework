"""
Enhanced Data Lineage Module
============================

Comprehensive data lineage tracking for ML pipelines.

Features:
- End-to-end data flow tracking
- Transformation lineage
- Model-to-data lineage
- Impact analysis
- Lineage visualization support

Author: Randy Tran
"""

import logging
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field, asdict
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LineageNodeType(str, Enum):
    """Types of lineage nodes."""
    DATA_SOURCE = "data_source"
    RAW_DATA = "raw_data"
    PROCESSED_DATA = "processed_data"
    FEATURE = "feature"
    MODEL = "model"
    PREDICTION = "prediction"
    REPORT = "report"
    TRANSFORMATION = "transformation"


class LineageEdgeType(str, Enum):
    """Types of lineage edges."""
    DERIVED_FROM = "derived_from"
    TRANSFORMED_BY = "transformed_by"
    TRAINED_ON = "trained_on"
    USED_FOR = "used_for"
    GENERATED_BY = "generated_by"


@dataclass
class LineageNode:
    """A node in the lineage graph."""
    node_id: str
    node_type: LineageNodeType
    name: str
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'node_id': self.node_id,
            'node_type': self.node_type.value,
            'name': self.name,
            'description': self.description,
            'metadata': self.metadata,
            'created_at': self.created_at,
            'tags': self.tags
        }


@dataclass
class LineageEdge:
    """An edge in the lineage graph."""
    source_id: str
    target_id: str
    edge_type: LineageEdgeType
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'source_id': self.source_id,
            'target_id': self.target_id,
            'edge_type': self.edge_type.value,
            'description': self.description,
            'metadata': self.metadata,
            'created_at': self.created_at
        }


class DataLineageTracker:
    """
    Enhanced data lineage tracker for ML pipelines.
    
    Provides comprehensive tracking of data flows, transformations,
    and relationships between data sources, features, and models.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.lineage_config = config.get('lineage', {})
        self.storage_path = Path(self.lineage_config.get('storage_path', 'metadata/lineage_graph.json'))
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # In-memory graph
        self.nodes: Dict[str, LineageNode] = {}
        self.edges: List[LineageEdge] = []
        
        # Load existing lineage
        self._load_lineage()
        
        logger.info("DataLineageTracker initialized")
    
    def _load_lineage(self):
        """Load lineage graph from storage."""
        if self.storage_path.exists():
            with open(self.storage_path, 'r') as f:
                data = json.load(f)
            
            # Load nodes
            for node_data in data.get('nodes', []):
                node = LineageNode(
                    node_id=node_data['node_id'],
                    node_type=LineageNodeType(node_data['node_type']),
                    name=node_data['name'],
                    description=node_data.get('description', ''),
                    metadata=node_data.get('metadata', {}),
                    created_at=node_data.get('created_at', datetime.now().isoformat()),
                    tags=node_data.get('tags', [])
                )
                self.nodes[node.node_id] = node
            
            # Load edges
            for edge_data in data.get('edges', []):
                edge = LineageEdge(
                    source_id=edge_data['source_id'],
                    target_id=edge_data['target_id'],
                    edge_type=LineageEdgeType(edge_data['edge_type']),
                    description=edge_data.get('description', ''),
                    metadata=edge_data.get('metadata', {}),
                    created_at=edge_data.get('created_at', datetime.now().isoformat())
                )
                self.edges.append(edge)
            
            logger.info(f"Loaded {len(self.nodes)} nodes and {len(self.edges)} edges")
    
    def _save_lineage(self):
        """Save lineage graph to storage."""
        data = {
            'nodes': [node.to_dict() for node in self.nodes.values()],
            'edges': [edge.to_dict() for edge in self.edges],
            'last_updated': datetime.now().isoformat(),
            'metadata': {
                'total_nodes': len(self.nodes),
                'total_edges': len(self.edges)
            }
        }
        
        with open(self.storage_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Lineage saved to: {self.storage_path}")
    
    def _generate_id(self, *args) -> str:
        """Generate a unique ID based on inputs."""
        content = "|".join(str(a) for a in args)
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def register_data_source(
        self,
        name: str,
        source_type: str,
        description: str = "",
        connection_info: Dict[str, Any] = None,
        tags: List[str] = None
    ) -> LineageNode:
        """
        Register a data source.
        
        Args:
            name: Data source name
            source_type: Type of source (database, file, api, etc.)
            description: Source description
            connection_info: Connection metadata (sanitized)
            tags: Optional tags
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("source", name, source_type)
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.DATA_SOURCE,
            name=name,
            description=description,
            metadata={
                'source_type': source_type,
                'connection_info': connection_info or {}
            },
            tags=tags or []
        )
        
        self.nodes[node_id] = node
        self._save_lineage()
        
        logger.info(f"Registered data source: {name}")
        return node
    
    def register_raw_data(
        self,
        name: str,
        source_id: str,
        path: str = None,
        schema: Dict[str, Any] = None,
        row_count: int = None,
        tags: List[str] = None
    ) -> LineageNode:
        """
        Register raw data extracted from a source.
        
        Args:
            name: Dataset name
            source_id: Parent source node ID
            path: File path or location
            schema: Data schema
            row_count: Number of rows
            tags: Optional tags
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("raw", name, source_id)
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.RAW_DATA,
            name=name,
            description=f"Raw data extracted from {source_id}",
            metadata={
                'path': path,
                'schema': schema or {},
                'row_count': row_count
            },
            tags=tags or []
        )
        
        self.nodes[node_id] = node
        
        # Create edge from source
        if source_id in self.nodes:
            edge = LineageEdge(
                source_id=source_id,
                target_id=node_id,
                edge_type=LineageEdgeType.DERIVED_FROM,
                description=f"Raw data extracted from source"
            )
            self.edges.append(edge)
        
        self._save_lineage()
        logger.info(f"Registered raw data: {name}")
        return node
    
    def register_transformation(
        self,
        name: str,
        input_ids: List[str],
        output_id: str,
        transformation_type: str,
        code_snippet: str = None,
        parameters: Dict[str, Any] = None
    ) -> LineageNode:
        """
        Register a data transformation.
        
        Args:
            name: Transformation name
            input_ids: Input node IDs
            output_id: Output node ID
            transformation_type: Type of transformation
            code_snippet: Optional code reference
            parameters: Transformation parameters
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("transform", name, datetime.now().isoformat())
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.TRANSFORMATION,
            name=name,
            description=f"Transformation: {transformation_type}",
            metadata={
                'transformation_type': transformation_type,
                'code_snippet': code_snippet,
                'parameters': parameters or {}
            }
        )
        
        self.nodes[node_id] = node
        
        # Create edges from inputs
        for input_id in input_ids:
            if input_id in self.nodes:
                edge = LineageEdge(
                    source_id=input_id,
                    target_id=node_id,
                    edge_type=LineageEdgeType.TRANSFORMED_BY,
                    description=f"Input to {name}"
                )
                self.edges.append(edge)
        
        # Create edge to output
        if output_id in self.nodes:
            edge = LineageEdge(
                source_id=node_id,
                target_id=output_id,
                edge_type=LineageEdgeType.GENERATED_BY,
                description=f"Output of {name}"
            )
            self.edges.append(edge)
        
        self._save_lineage()
        logger.info(f"Registered transformation: {name}")
        return node
    
    def register_processed_data(
        self,
        name: str,
        input_ids: List[str],
        path: str = None,
        schema: Dict[str, Any] = None,
        row_count: int = None,
        feature_count: int = None,
        tags: List[str] = None
    ) -> LineageNode:
        """
        Register processed/transformed data.
        
        Args:
            name: Dataset name
            input_ids: Input node IDs (raw data or other processed data)
            path: File path
            schema: Data schema
            row_count: Number of rows
            feature_count: Number of features
            tags: Optional tags
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("processed", name, datetime.now().isoformat())
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.PROCESSED_DATA,
            name=name,
            description=f"Processed data: {name}",
            metadata={
                'path': path,
                'schema': schema or {},
                'row_count': row_count,
                'feature_count': feature_count
            },
            tags=tags or []
        )
        
        self.nodes[node_id] = node
        
        # Create edges from inputs
        for input_id in input_ids:
            if input_id in self.nodes:
                edge = LineageEdge(
                    source_id=input_id,
                    target_id=node_id,
                    edge_type=LineageEdgeType.DERIVED_FROM,
                    description=f"Derived from {input_id}"
                )
                self.edges.append(edge)
        
        self._save_lineage()
        logger.info(f"Registered processed data: {name}")
        return node
    
    def register_feature(
        self,
        name: str,
        source_id: str,
        feature_type: str,
        description: str = "",
        transformation_logic: str = None
    ) -> LineageNode:
        """
        Register a feature.
        
        Args:
            name: Feature name
            source_id: Source data node ID
            feature_type: Type of feature
            description: Feature description
            transformation_logic: How the feature is computed
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("feature", name, source_id)
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.FEATURE,
            name=name,
            description=description,
            metadata={
                'feature_type': feature_type,
                'transformation_logic': transformation_logic
            }
        )
        
        self.nodes[node_id] = node
        
        # Create edge from source
        if source_id in self.nodes:
            edge = LineageEdge(
                source_id=source_id,
                target_id=node_id,
                edge_type=LineageEdgeType.DERIVED_FROM,
                description=f"Feature derived from data"
            )
            self.edges.append(edge)
        
        self._save_lineage()
        logger.info(f"Registered feature: {name}")
        return node
    
    def register_model(
        self,
        model_id: str,
        name: str,
        training_data_ids: List[str],
        feature_ids: List[str],
        algorithm: str,
        hyperparameters: Dict[str, Any] = None,
        metrics: Dict[str, float] = None
    ) -> LineageNode:
        """
        Register a model with its training lineage.
        
        Args:
            model_id: Model identifier
            name: Model name
            training_data_ids: Training data node IDs
            feature_ids: Feature node IDs
            algorithm: Algorithm used
            hyperparameters: Model hyperparameters
            metrics: Performance metrics
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("model", model_id)
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.MODEL,
            name=name,
            description=f"Model: {algorithm}",
            metadata={
                'model_id': model_id,
                'algorithm': algorithm,
                'hyperparameters': hyperparameters or {},
                'metrics': metrics or {}
            },
            tags=[algorithm]
        )
        
        self.nodes[node_id] = node
        
        # Create edges from training data
        for data_id in training_data_ids:
            if data_id in self.nodes:
                edge = LineageEdge(
                    source_id=data_id,
                    target_id=node_id,
                    edge_type=LineageEdgeType.TRAINED_ON,
                    description=f"Model trained on data"
                )
                self.edges.append(edge)
        
        # Create edges from features
        for feature_id in feature_ids:
            if feature_id in self.nodes:
                edge = LineageEdge(
                    source_id=feature_id,
                    target_id=node_id,
                    edge_type=LineageEdgeType.USED_FOR,
                    description=f"Feature used in model"
                )
                self.edges.append(edge)
        
        self._save_lineage()
        logger.info(f"Registered model: {name}")
        return node
    
    def register_prediction(
        self,
        name: str,
        model_id: str,
        input_data_id: str,
        output_path: str = None,
        prediction_count: int = None
    ) -> LineageNode:
        """
        Register predictions generated by a model.
        
        Args:
            name: Prediction batch name
            model_id: Model node ID
            input_data_id: Input data node ID
            output_path: Output file path
            prediction_count: Number of predictions
        
        Returns:
            Created LineageNode
        """
        node_id = self._generate_id("prediction", name, datetime.now().isoformat())
        
        node = LineageNode(
            node_id=node_id,
            node_type=LineageNodeType.PREDICTION,
            name=name,
            description=f"Predictions from {model_id}",
            metadata={
                'output_path': output_path,
                'prediction_count': prediction_count
            }
        )
        
        self.nodes[node_id] = node
        
        # Create edges
        if model_id in self.nodes:
            edge = LineageEdge(
                source_id=model_id,
                target_id=node_id,
                edge_type=LineageEdgeType.GENERATED_BY,
                description=f"Predictions generated by model"
            )
            self.edges.append(edge)
        
        if input_data_id in self.nodes:
            edge = LineageEdge(
                source_id=input_data_id,
                target_id=node_id,
                edge_type=LineageEdgeType.USED_FOR,
                description=f"Input data for predictions"
            )
            self.edges.append(edge)
        
        self._save_lineage()
        logger.info(f"Registered predictions: {name}")
        return node
    
    def get_upstream_lineage(
        self,
        node_id: str,
        max_depth: int = 10
    ) -> Dict[str, Any]:
        """
        Get all upstream dependencies of a node.
        
        Args:
            node_id: Node identifier
            max_depth: Maximum traversal depth
        
        Returns:
            Lineage graph with upstream nodes and edges
        """
        if node_id not in self.nodes:
            return {'nodes': [], 'edges': []}
        
        visited_nodes: Set[str] = set()
        visited_edges: List[LineageEdge] = []
        
        def traverse_upstream(current_id: str, depth: int):
            if depth > max_depth or current_id in visited_nodes:
                return
            
            visited_nodes.add(current_id)
            
            # Find incoming edges
            for edge in self.edges:
                if edge.target_id == current_id and edge.source_id not in visited_nodes:
                    visited_edges.append(edge)
                    traverse_upstream(edge.source_id, depth + 1)
        
        traverse_upstream(node_id, 0)
        
        return {
            'nodes': [self.nodes[nid].to_dict() for nid in visited_nodes if nid in self.nodes],
            'edges': [edge.to_dict() for edge in visited_edges]
        }
    
    def get_downstream_lineage(
        self,
        node_id: str,
        max_depth: int = 10
    ) -> Dict[str, Any]:
        """
        Get all downstream dependents of a node.
        
        Args:
            node_id: Node identifier
            max_depth: Maximum traversal depth
        
        Returns:
            Lineage graph with downstream nodes and edges
        """
        if node_id not in self.nodes:
            return {'nodes': [], 'edges': []}
        
        visited_nodes: Set[str] = set()
        visited_edges: List[LineageEdge] = []
        
        def traverse_downstream(current_id: str, depth: int):
            if depth > max_depth or current_id in visited_nodes:
                return
            
            visited_nodes.add(current_id)
            
            # Find outgoing edges
            for edge in self.edges:
                if edge.source_id == current_id and edge.target_id not in visited_nodes:
                    visited_edges.append(edge)
                    traverse_downstream(edge.target_id, depth + 1)
        
        traverse_downstream(node_id, 0)
        
        return {
            'nodes': [self.nodes[nid].to_dict() for nid in visited_nodes if nid in self.nodes],
            'edges': [edge.to_dict() for edge in visited_edges]
        }
    
    def get_full_lineage(self, node_id: str) -> Dict[str, Any]:
        """
        Get complete lineage (upstream + downstream) for a node.
        
        Args:
            node_id: Node identifier
        
        Returns:
            Complete lineage graph
        """
        upstream = self.get_upstream_lineage(node_id)
        downstream = self.get_downstream_lineage(node_id)
        
        # Combine and deduplicate
        all_node_ids = set()
        nodes = []
        edges = []
        
        for node in upstream['nodes'] + downstream['nodes']:
            if node['node_id'] not in all_node_ids:
                all_node_ids.add(node['node_id'])
                nodes.append(node)
        
        edge_keys = set()
        for edge in upstream['edges'] + downstream['edges']:
            key = f"{edge['source_id']}-{edge['target_id']}"
            if key not in edge_keys:
                edge_keys.add(key)
                edges.append(edge)
        
        return {'nodes': nodes, 'edges': edges}
    
    def impact_analysis(self, node_id: str) -> Dict[str, Any]:
        """
        Analyze the impact of changes to a node.
        
        Args:
            node_id: Node identifier
        
        Returns:
            Impact analysis report
        """
        downstream = self.get_downstream_lineage(node_id)
        
        # Categorize impacts
        impacts = {
            'models': [],
            'predictions': [],
            'reports': [],
            'other': []
        }
        
        for node in downstream['nodes']:
            if node['node_id'] == node_id:
                continue
            
            node_type = node['node_type']
            if node_type == LineageNodeType.MODEL.value:
                impacts['models'].append(node)
            elif node_type == LineageNodeType.PREDICTION.value:
                impacts['predictions'].append(node)
            elif node_type == LineageNodeType.REPORT.value:
                impacts['reports'].append(node)
            else:
                impacts['other'].append(node)
        
        return {
            'source_node': node_id,
            'total_downstream_nodes': len(downstream['nodes']) - 1,
            'impacts': impacts,
            'risk_level': 'high' if len(impacts['models']) > 0 else 'medium' if len(impacts['predictions']) > 0 else 'low'
        }
    
    def get_node(self, node_id: str) -> Optional[LineageNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)
    
    def find_nodes(
        self,
        node_type: LineageNodeType = None,
        name_pattern: str = None,
        tags: List[str] = None
    ) -> List[LineageNode]:
        """Find nodes matching criteria."""
        results = list(self.nodes.values())
        
        if node_type:
            results = [n for n in results if n.node_type == node_type]
        
        if name_pattern:
            results = [n for n in results if name_pattern.lower() in n.name.lower()]
        
        if tags:
            results = [n for n in results if any(t in n.tags for t in tags)]
        
        return results
    
    def export_lineage(self, format: str = "json") -> str:
        """
        Export lineage graph.
        
        Args:
            format: Export format (json, dot)
        
        Returns:
            Exported lineage string
        """
        if format == "json":
            return json.dumps({
                'nodes': [n.to_dict() for n in self.nodes.values()],
                'edges': [e.to_dict() for e in self.edges]
            }, indent=2)
        
        elif format == "dot":
            # Graphviz DOT format
            lines = ["digraph lineage {"]
            lines.append("  rankdir=LR;")
            
            # Node styles
            styles = {
                LineageNodeType.DATA_SOURCE: "shape=cylinder, style=filled, fillcolor=lightblue",
                LineageNodeType.RAW_DATA: "shape=box, style=filled, fillcolor=lightyellow",
                LineageNodeType.PROCESSED_DATA: "shape=box, style=filled, fillcolor=lightgreen",
                LineageNodeType.FEATURE: "shape=diamond, style=filled, fillcolor=lightpink",
                LineageNodeType.MODEL: "shape=component, style=filled, fillcolor=lightcoral",
                LineageNodeType.PREDICTION: "shape=note, style=filled, fillcolor=lightgray",
                LineageNodeType.TRANSFORMATION: "shape=oval, style=filled, fillcolor=white",
            }
            
            for node in self.nodes.values():
                style = styles.get(node.node_type, "shape=box")
                lines.append(f'  "{node.node_id}" [label="{node.name}", {style}];')
            
            for edge in self.edges:
                label = edge.edge_type.value.replace("_", " ")
                lines.append(f'  "{edge.source_id}" -> "{edge.target_id}" [label="{label}"];')
            
            lines.append("}")
            return "\n".join(lines)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def get_lineage_summary(self) -> Dict[str, Any]:
        """Get summary of the lineage graph."""
        type_counts = {}
        for node in self.nodes.values():
            type_counts[node.node_type.value] = type_counts.get(node.node_type.value, 0) + 1
        
        return {
            'total_nodes': len(self.nodes),
            'total_edges': len(self.edges),
            'node_types': type_counts,
            'last_updated': datetime.now().isoformat()
        }
    
    def print_summary(self):
        """Print lineage summary."""
        summary = self.get_lineage_summary()
        
        print("\n" + "="*60)
        print("DATA LINEAGE SUMMARY")
        print("="*60)
        print(f"\nTotal Nodes: {summary['total_nodes']}")
        print(f"Total Edges: {summary['total_edges']}")
        print("\nNode Types:")
        for node_type, count in summary['node_types'].items():
            print(f"  - {node_type}: {count}")
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize tracker
    tracker = DataLineageTracker(config)
    
    # Register data source
    source = tracker.register_data_source(
        name="Transaction Database",
        source_type="postgresql",
        description="Main transaction database"
    )
    
    # Register raw data
    raw_data = tracker.register_raw_data(
        name="transactions_raw.csv",
        source_id=source.node_id,
        path="data/raw/transactions.csv",
        row_count=100000
    )
    
    # Register processed data
    processed_data = tracker.register_processed_data(
        name="transactions_processed.csv",
        input_ids=[raw_data.node_id],
        path="data/processed/transactions.csv",
        row_count=95000,
        feature_count=20
    )
    
    # Register features
    feature1 = tracker.register_feature(
        name="amount",
        source_id=processed_data.node_id,
        feature_type="numeric",
        description="Transaction amount"
    )
    
    feature2 = tracker.register_feature(
        name="hour",
        source_id=processed_data.node_id,
        feature_type="numeric",
        description="Hour of transaction"
    )
    
    # Register model
    model = tracker.register_model(
        model_id="v1.0.0",
        name="Fraud Detection Model",
        training_data_ids=[processed_data.node_id],
        feature_ids=[feature1.node_id, feature2.node_id],
        algorithm="XGBoost",
        metrics={'auc': 0.95, 'f1': 0.87}
    )
    
    # Print summary
    tracker.print_summary()
    
    # Get lineage
    print("\nModel Lineage:")
    lineage = tracker.get_upstream_lineage(model.node_id)
    for node in lineage['nodes']:
        print(f"  - {node['name']} ({node['node_type']})")
    
    # Impact analysis
    print("\nImpact Analysis (if raw data changes):")
    impact = tracker.impact_analysis(raw_data.node_id)
    print(f"  Risk Level: {impact['risk_level']}")
    print(f"  Models Affected: {len(impact['impacts']['models'])}")


if __name__ == '__main__':
    main()