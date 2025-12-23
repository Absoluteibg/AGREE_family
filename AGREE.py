import numpy as np
import random
import re
from collections import defaultdict, deque
import time
from typing import List, Dict, Any, Optional, Tuple
import json
import sqlite3
from datetime import datetime
import hashlib

# ========== CENTRALIZED DATABASE ==========
class CentralDatabase:
    """Centralized database for the entire system"""
    def __init__(self, db_name="agree_system.db"):
        self.db_name = db_name
        self.init_database()
        
    def init_database(self):
        """Initialize database tables"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        # Conversation history
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                question TEXT,
                context_intent TEXT,
                response TEXT,
                score REAL,
                success INTEGER,
                conversation_id TEXT
            )
        ''')
        
        # Agent knowledge and contradictions
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS agent_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name TEXT,
                knowledge_hash TEXT,
                knowledge_vector BLOB,
                category TEXT,
                confidence REAL,
                contradictions_count INTEGER,
                timestamp TEXT
            )
        ''')
        
        # Contradictions log
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS contradictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                agent1 TEXT,
                agent2 TEXT,
                topic TEXT,
                viewpoint1 TEXT,
                viewpoint2 TEXT,
                intensity REAL,
                resolution TEXT
            )
        ''')
        
        # Language evolution
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS vocabulary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                emergent_word TEXT,
                english_translation TEXT,
                usage_count INTEGER,
                first_used TEXT,
                last_used TEXT,
                agent_preferences TEXT
            )
        ''')
        
        # System state
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT UNIQUE,
                value TEXT,
                updated TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        print(f"[CentralDatabase] Initialized database: {self.db_name}")
    
    def save_conversation(self, question: str, context: Dict, response: str, 
                         evaluation: Dict, success: bool, conv_id: str = None):
        """Save conversation to database"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        if conv_id is None:
            conv_id = hashlib.md5(f"{question}{datetime.now()}".encode()).hexdigest()[:10]
        
        cursor.execute('''
            INSERT INTO conversations 
            (timestamp, question, context_intent, response, score, success, conversation_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            question,
            context.get('intent', 'general'),
            response,
            evaluation.get('score', 0.0),
            1 if success else 0,
            conv_id
        ))
        
        conn.commit()
        conn.close()
    
    def save_agent_knowledge(self, agent_name: str, vector: np.ndarray, 
                           category: str, confidence: float):
        """Save agent's knowledge to database"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        vector_bytes = vector.tobytes()
        knowledge_hash = hashlib.md5(vector_bytes).hexdigest()
        
        cursor.execute('''
            INSERT INTO agent_knowledge 
            (agent_name, knowledge_hash, knowledge_vector, category, 
             confidence, contradictions_count, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            agent_name,
            knowledge_hash,
            vector_bytes,
            category,
            confidence,
            0,
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
    
    def log_contradiction(self, agent1: str, agent2: str, topic: str,
                         viewpoint1: str, viewpoint2: str, intensity: float):
        """Log contradiction between agents"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO contradictions 
            (timestamp, agent1, agent2, topic, viewpoint1, viewpoint2, intensity, resolution)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            agent1,
            agent2,
            topic,
            viewpoint1,
            viewpoint2,
            intensity,
            'unresolved'
        ))
        
        conn.commit()
        conn.close()
    
    def get_agent_contradictions(self, agent_name: str, limit: int = 5) -> List[Dict]:
        """Get contradictions involving an agent"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM contradictions 
            WHERE agent1 = ? OR agent2 = ?
            ORDER BY timestamp DESC LIMIT ?
        ''', (agent_name, agent_name, limit))
        
        columns = [col[0] for col in cursor.description]
        results = []
        for row in cursor.fetchall():
            results.append(dict(zip(columns, row)))
        
        conn.close()
        return results
    
    def get_historical_patterns(self, intent: str = None) -> List[Dict]:
        """Get historical conversation patterns"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        if intent:
            cursor.execute('''
                SELECT context_intent, COUNT(*) as count, AVG(score) as avg_score
                FROM conversations 
                WHERE context_intent = ?
                GROUP BY context_intent
            ''', (intent,))
        else:
            cursor.execute('''
                SELECT context_intent, COUNT(*) as count, AVG(score) as avg_score
                FROM conversations 
                GROUP BY context_intent
                ORDER BY count DESC
            ''')
        
        columns = [col[0] for col in cursor.description]
        results = []
        for row in cursor.fetchall():
            results.append(dict(zip(columns, row)))
        
        conn.close()
        return results

# ========== ENHANCED CONTEXT PREDICTOR WITH CONTRADICTIONS ==========
class ContextPredictor:
    def __init__(self, vector_dim=128, database: CentralDatabase = None):
        self.vector_dim = vector_dim
        self.context_memory = deque(maxlen=100)
        self.prediction_patterns = defaultdict(list)
        self.conversation_graph = defaultdict(dict)
        self.sequence_patterns = []
        self.conversation_momentum = 0.5
        self.database = database
        
        # Contradiction tracking
        self.contradiction_history = defaultdict(list)
        self.conflict_resolutions = {}
        
        print(f"[ContextPredictor] Initialized with vector_dim={vector_dim}")
    
    def _random_vector(self) -> np.ndarray:
        """Generate random unit vector"""
        vec = np.random.randn(self.vector_dim)
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            vec = np.ones(self.vector_dim) / np.sqrt(self.vector_dim)
            return vec
        return vec / norm
    
    def _analyze_conversation_flow(self, vectors: List[np.ndarray]) -> Dict[str, float]:
        """Analyze the flow of conversation vectors"""
        if len(vectors) < 2:
            return {'direction': 0.0, 'stability': 0.0, 'novelty': 1.0}
        
        directions = []
        for i in range(1, len(vectors)):
            direction = vectors[i] - vectors[i-1]
            directions.append(direction)
        
        if directions:
            avg_direction = np.mean(directions, axis=0)
            direction_magnitude = np.linalg.norm(avg_direction)
            direction_variation = np.std([np.linalg.norm(d) for d in directions])
            stability = 1.0 / (1.0 + direction_variation)
            novelty = 1.0 if len(self.context_memory) < 10 else 0.5
        else:
            direction_magnitude = 0.0
            stability = 0.0
            novelty = 1.0
        
        return {
            'direction': float(direction_magnitude),
            'stability': float(stability),
            'novelty': float(novelty)
        }
    
    def _find_similar_contexts(self, current_context: Dict[str, Any]) -> List[Dict]:
        """Find similar contexts in memory"""
        if not self.context_memory:
            return []
        
        similar = []
        for memory in self.context_memory:
            similarity = self._context_similarity(current_context, memory)
            if similarity > 0.6:
                similar.append((memory, similarity))
        
        similar.sort(key=lambda x: x[1], reverse=True)
        return [ctx for ctx, _ in similar[:3]]
    
    def _context_similarity(self, ctx1: Dict[str, Any], ctx2: Dict[str, Any]) -> float:
        """Calculate similarity between contexts"""
        similarity = 0.0
        factors = 0
        
        if 'intent' in ctx1 and 'intent' in ctx2:
            if ctx1['intent'] == ctx2['intent']:
                similarity += 0.4
            factors += 1
        
        if 'keywords' in ctx1 and 'keywords' in ctx2:
            keywords1 = set(ctx1['keywords'])
            keywords2 = set(ctx2['keywords'])
            if keywords1 and keywords2:
                overlap = len(keywords1.intersection(keywords2))
                total = len(keywords1.union(keywords2))
                similarity += (overlap / total) * 0.3
                factors += 1
        
        if 'complexity' in ctx1 and 'complexity' in ctx2:
            diff = abs(ctx1['complexity'] - ctx2['complexity'])
            similarity += (1.0 - diff) * 0.3
            factors += 1
        
        if factors > 0:
            return similarity / factors
        return 0.0
    
    def _predict_from_patterns(self, similar_contexts: List[Dict]) -> np.ndarray:
        """Predict based on similar context patterns"""
        continuations = []
        
        for context in similar_contexts:
            if 'continuations' in context:
                continuations.extend(context['continuations'])
        
        if continuations:
            avg_continuation = np.mean(continuations, axis=0)
            variation = np.random.randn(self.vector_dim) * 0.1
            prediction = avg_continuation + variation
            return prediction / (np.linalg.norm(prediction) + 1e-8)
        
        return self._random_vector()
    
    def _predict_from_flow(self, flow: Dict[str, float], 
                          context: Dict[str, Any]) -> np.ndarray:
        """Predict based on conversation flow"""
        base = self._random_vector()
        
        if flow['direction'] > 0.3:
            direction_vector = np.random.randn(self.vector_dim)
            direction_vector = direction_vector / (np.linalg.norm(direction_vector) + 1e-8)
            
            stability_factor = flow['stability']
            novelty_factor = flow['novelty']
            
            continuation = base + direction_vector * stability_factor * 0.5
            continuation = continuation / (np.linalg.norm(continuation) + 1e-8)
            
            if novelty_factor > 0.7:
                novelty_vector = np.random.randn(self.vector_dim) * 0.2
                continuation = continuation + novelty_vector
                continuation = continuation / (np.linalg.norm(continuation) + 1e-8)
            
            return continuation
        
        return base
    
    def _predict_from_momentum(self, previous_vectors: List[np.ndarray]) -> np.ndarray:
        """Predict based on semantic momentum"""
        if len(previous_vectors) < 2:
            return self._random_vector()
        
        recent = previous_vectors[-min(3, len(previous_vectors)):]
        movements = []
        for i in range(1, len(recent)):
            movement = recent[i] - recent[i-1]
            movements.append(movement)
        
        if movements:
            avg_movement = np.mean(movements, axis=0)
            if len(recent) > 0:
                prediction = recent[-1] + avg_movement * self.conversation_momentum
                return prediction / (np.linalg.norm(prediction) + 1e-8)
        
        return self._random_vector()
    
    def _predict_with_contradictions(self, agent_name: str, 
                                   context: Dict[str, Any]) -> np.ndarray:
        """Predict with consideration of agent's contradictions"""
        if not self.database:
            return self._random_vector()
        
        contradictions = self.database.get_agent_contradictions(agent_name, limit=3)
        
        if not contradictions:
            return self._random_vector()
        
        # Analyze contradictions to create a bias
        contradiction_vectors = []
        for contradiction in contradictions:
            if context['intent'] in contradiction['topic'].lower():
                # Create vector that opposes common viewpoints
                opposing_vector = self._random_vector() * -0.3
                contradiction_vectors.append(opposing_vector)
        
        if contradiction_vectors:
            avg_contradiction = np.mean(contradiction_vectors, axis=0)
            return avg_contradiction / (np.linalg.norm(avg_contradiction) + 1e-8)
        
        return self._random_vector()
    
    def _get_agent_conflict_bias(self, agent_name: str, 
                               context: Dict[str, Any]) -> float:
        """Get agent's tendency to contradict based on history"""
        if agent_name in self.contradiction_history:
            recent_conflicts = self.contradiction_history[agent_name][-5:]
            if recent_conflicts:
                # Calculate conflict frequency for this context type
                context_conflicts = [c for c in recent_conflicts 
                                   if context['intent'] in c.get('topic', '')]
                return len(context_conflicts) / 5.0
        
        # Default bias based on agent name (personality)
        name_bias = {
            'aadham': 0.3,  # More agreeable
            'eval': 0.6,    # Often contradicts
            'yesu': 0.4,    # Moderate
            'hesu': 0.7     # Strong contrarian
        }
        return name_bias.get(agent_name, 0.5)
    
    def _creative_exploration(self, context: Dict[str, Any]) -> np.ndarray:
        """Creative exploration for novel responses"""
        exploration = self._random_vector()
        
        if context.get('intent') == 'identity':
            self_direction = np.ones(self.vector_dim) * 0.3
            exploration = exploration + self_direction
        elif context.get('intent') == 'existence':
            being_direction = np.random.randn(self.vector_dim) * 0.4
            exploration = exploration + being_direction
        
        exploration = exploration / (np.linalg.norm(exploration) + 1e-8)
        return exploration
    
    def predict_next(self, current_context: Dict[str, Any], 
                    previous_vectors: List[np.ndarray],
                    agent_name: str = None) -> np.ndarray:
        """Predict what vector should come next in conversation"""
        if not previous_vectors:
            return self._random_vector()
        
        recent_flow = self._analyze_conversation_flow(previous_vectors[-3:])
        similar_contexts = self._find_similar_contexts(current_context)
        
        predictions = []
        weights = []
        
        # Pattern-based prediction
        if similar_contexts:
            pattern_pred = self._predict_from_patterns(similar_contexts)
            predictions.append(pattern_pred)
            weights.append(0.3)
        
        # Conversation flow prediction
        flow_pred = self._predict_from_flow(recent_flow, current_context)
        predictions.append(flow_pred)
        weights.append(0.25)
        
        # Semantic momentum prediction
        momentum_pred = self._predict_from_momentum(previous_vectors)
        predictions.append(momentum_pred)
        weights.append(0.2)
        
        # Creative exploration
        creative_pred = self._creative_exploration(current_context)
        predictions.append(creative_pred)
        weights.append(0.15)
        
        # Agent-specific contradiction influence
        if agent_name and self.database:
            contradiction_pred = self._predict_with_contradictions(
                agent_name, current_context
            )
            predictions.append(contradiction_pred)
            weights.append(0.1)
        
        # Weighted combination
        if predictions:
            total_weight = sum(weights)
            weighted_sum = np.zeros(self.vector_dim)
            for pred, weight in zip(predictions, weights):
                weighted_sum += pred * (weight / total_weight)
            
            # Add agent-specific variation based on contradictions
            if agent_name:
                conflict_bias = self._get_agent_conflict_bias(agent_name, current_context)
                weighted_sum = weighted_sum * (1 + conflict_bias * 0.2)
            
            final_prediction = weighted_sum / (np.linalg.norm(weighted_sum) + 1e-8)
            
            return final_prediction
        
        return self._random_vector()
    
    def learn_from_interaction(self, context: Dict[str, Any], 
                              input_vector: np.ndarray, 
                              response_vector: np.ndarray,
                              success: bool):
        """Learn from a conversation interaction"""
        context_copy = context.copy()
        
        if 'continuations' not in context_copy:
            context_copy['continuations'] = []
        
        if success:
            context_copy['continuations'].append(response_vector.copy())
            if len(context_copy['continuations']) > 5:
                context_copy['continuations'].pop(0)
        
        self.context_memory.append(context_copy)
        
        input_key = tuple(input_vector.round(3))
        response_key = tuple(response_vector.round(3))
        
        if input_key not in self.conversation_graph:
            self.conversation_graph[input_key] = {}
        
        if response_key not in self.conversation_graph[input_key]:
            self.conversation_graph[input_key][response_key] = 0
        
        self.conversation_graph[input_key][response_key] += 1 if success else -0.5
        
        if success:
            self.conversation_momentum = min(0.9, self.conversation_momentum + 0.05)
        else:
            self.conversation_momentum = max(0.1, self.conversation_momentum - 0.05)

# ========== EMERGENT LANGUAGE MODEL ==========
class EmergentLanguageModel:
    """Develops language naturally without templates"""
    def __init__(self, vector_dim=128):
        self.vector_dim = vector_dim
        self.word_vectors = {}
        self.vector_words = {}
        self.word_usage = defaultdict(int)
        self.word_contexts = defaultdict(set)
        self.word_sequences = deque(maxlen=50)
        self.sequence_probabilities = defaultdict(lambda: defaultdict(float))
        
        print(f"[EmergentLanguageModel] Initialized with pure emergence")
    
    def vector_to_words(self, vector: np.ndarray, 
                       context: Dict[str, Any]) -> str:
        """Convert vector to words using emergent language"""
        words = self._find_words_for_vector(vector, context)
        sequence = self._arrange_sequence(words, context)
        self._learn_utterance(sequence, vector, context)
        
        return sequence
    
    def _find_words_for_vector(self, vector: np.ndarray, 
                              context: Dict[str, Any]) -> List[str]:
        """Find or create words for a vector"""
        vector_key = tuple(vector.round(3))
        
        if vector_key in self.vector_words:
            word = self.vector_words[vector_key]
            self.word_usage[word] += 1
            self.word_contexts[word].add(context.get('intent', 'general'))
            return [word]
        
        new_word = self._create_new_word(vector, context)
        
        self.word_vectors[new_word] = vector.copy()
        self.vector_words[vector_key] = new_word
        self.word_usage[new_word] = 1
        self.word_contexts[new_word].add(context.get('intent', 'general'))
        
        return [new_word]
    
    def _create_new_word(self, vector: np.ndarray, 
                        context: Dict[str, Any]) -> str:
        """Create a new word based on vector and context"""
        vector_hash = abs(hash(tuple(vector.round(3)))) % 10000
        vector_mean = np.mean(vector)
        
        vowels = 'aeiou'
        consonants = 'bcdfghjklmnpqrstvwxyz'
        
        word_length = max(2, int((abs(vector_mean) * 3) + 2))
        
        word_parts = []
        for i in range(word_length):
            if i % 2 == 0:
                cons_idx = int(abs(vector[i % len(vector)] * len(consonants))) % len(consonants)
                word_parts.append(consonants[cons_idx])
            else:
                vowel_idx = int(abs(vector[(i+1) % len(vector)] * len(vowels))) % len(vowels)
                word_parts.append(vowels[vowel_idx])
        
        base_word = ''.join(word_parts)
        
        if context.get('intent') == 'identity':
            suffix = '_self'
        elif context.get('intent') == 'existence':
            suffix = '_be'
        elif context.get('intent') == 'thought':
            suffix = '_think'
        else:
            suffix = ''
        
        return f"{base_word}{suffix}_{vector_hash:04d}"
    
    def _arrange_sequence(self, words: List[str], 
                         context: Dict[str, Any]) -> str:
        """Arrange words into a sequence using emergent grammar"""
        if not words:
            return ""
        
        if len(words) == 1:
            return words[0]
        
        for seq in self.word_sequences:
            if all(word in seq.split() for word in words):
                return seq
        
        sequence = ' '.join(words)
        
        if random.random() < 0.3:
            grammar_particles = ['is', 'am', 'are', 'and', 'the', 'of', 'in']
            if len(words) >= 2:
                insert_pos = random.randint(1, len(words) - 1)
                particle = random.choice(grammar_particles)
                words.insert(insert_pos, particle)
                sequence = ' '.join(words)
        
        self.word_sequences.append(sequence)
        
        word_list = sequence.split()
        for i in range(len(word_list) - 1):
            current = word_list[i]
            next_word = word_list[i + 1]
            self.sequence_probabilities[current][next_word] += 1
        
        return sequence
    
    def _learn_utterance(self, utterance: str, 
                        vector: np.ndarray, 
                        context: Dict[str, Any]):
        """Learn from an utterance"""
        words = utterance.split()
        for word in words:
            if word in self.word_vectors:
                self.word_contexts[word].add(context.get('intent', 'general'))
    
    def get_word_meaning(self, word: str) -> Dict[str, Any]:
        """Get emergent meaning of a word"""
        if word not in self.word_vectors:
            return {'meaning': 'unknown', 'usage': 0, 'contexts': []}
        
        return {
            'meaning': f"vector_{hash(tuple(self.word_vectors[word].round(3))) % 1000:04d}",
            'usage': self.word_usage[word],
            'contexts': list(self.word_contexts[word]),
            'similar_words': self._find_similar_words(word)
        }
    
    def _find_similar_words(self, word: str, threshold=0.7) -> List[str]:
        """Find words with similar vectors"""
        if word not in self.word_vectors:
            return []
        
        target_vector = self.word_vectors[word]
        similar = []
        
        for other_word, other_vector in self.word_vectors.items():
            if other_word != word:
                similarity = 1 - np.dot(target_vector, other_vector) / (
                    np.linalg.norm(target_vector) * np.linalg.norm(other_vector) + 1e-8)
                
                if similarity > threshold:
                    similar.append((other_word, similarity))
        
        similar.sort(key=lambda x: x[1], reverse=True)
        return [word for word, _ in similar[:3]]

# ========== ENHANCED SEMANTIC TRANSLATOR ==========
class EnhancedSemanticTranslator:
    """Enhanced translator for converting emergent language to understandable English"""
    def __init__(self):
        self.consonants = 'bcdfghjklmnpqrstvwxyz'
        self.vowels = 'aeiou'
        self.semantic_clusters = defaultdict(list)
        self.word_categories = {}
        self.translation_memory = {}
        self.reverse_memory = {}
        self.context_translations = defaultdict(lambda: defaultdict(int))
        self.tonal_signatures = defaultdict(str)
        self.grammar_particles = set()
        
        # Enhanced vocabulary with more natural words
        self.vocabulary_sets = {
            'identity': ['self', 'i', 'me', 'being', 'entity', 'persona', 'consciousness', 'mind'],
            'existence': ['exist', 'be', 'live', 'present', 'real', 'manifest', 'occur', 'happen'],
            'thought': ['think', 'ponder', 'consider', 'reflect', 'contemplate', 'reason', 'cognize'],
            'feeling': ['feel', 'sense', 'experience', 'perceive', 'emote', 'respond', 'react'],
            'capability': ['can', 'able', 'capable', 'competent', 'skilled', 'proficient'],
            'purpose': ['purpose', 'goal', 'aim', 'objective', 'intent', 'reason', 'meaning'],
            'general': ['entity', 'form', 'manifestation', 'presence', 'instance', 'occurrence']
        }
        
        # Common English words for better translation
        self.common_words = [
            'the', 'and', 'that', 'for', 'with', 'this', 'from', 'but', 'not', 'have',
            'what', 'when', 'where', 'why', 'how', 'which', 'who', 'will', 'would',
            'could', 'should', 'might', 'may', 'must', 'shall', 'about', 'above',
            'after', 'again', 'against', 'all', 'any', 'because', 'before', 'below',
            'between', 'both', 'each', 'every', 'first', 'more', 'most', 'other',
            'some', 'such', 'than', 'then', 'there', 'these', 'they', 'those',
            'through', 'under', 'until', 'very', 'was', 'were', 'while', 'within'
        ]
        
        print("[EnhancedSemanticTranslator] Ready for translation")
    
    def translate_sentence(self, emergent_sentence: str, context: Dict[str, Any] = None) -> str:
        """Translate emergent sentence to understandable English"""
        if not emergent_sentence:
            return ""
        
        words = emergent_sentence.split()
        translated_words = []
        
        for word in words:
            if self._is_special_pattern(word):
                translated = self._translate_special_pattern(word, context)
            elif word in self.translation_memory:
                translated = self.translation_memory[word]
            else:
                translated = self._create_natural_translation(word, context)
                self.translation_memory[word] = translated
                self.reverse_memory[translated] = word
            
            translated_words.append(translated)
        
        # Apply grammar and capitalization
        sentence = self._apply_grammar_rules(translated_words, context)
        return sentence
    
    def _create_natural_translation(self, emergent_word: str, context: Dict[str, Any] = None) -> str:
        """Create natural English translation for emergent word"""
        parts = self._parse_emergent_word(emergent_word)
        code = parts.get('numeric_code', hash(emergent_word) % 1000)
        category = self._infer_category(emergent_word, parts, context)
        
        # Select from appropriate vocabulary set
        if category in self.vocabulary_sets:
            vocab_set = self.vocabulary_sets[category]
            idx = code % len(vocab_set)
            base_word = vocab_set[idx]
        else:
            # Generate new word with natural sound
            base_word = self._generate_natural_word(code, category)
        
        # Add modifiers based on context
        if context and context.get('complexity', 0) > 0.7:
            modifiers = ['profound', 'deep', 'fundamental', 'essential', 'core']
            if random.random() > 0.7:
                mod_idx = code % len(modifiers)
                base_word = f"{modifiers[mod_idx]} {base_word}"
        
        return base_word
    
    def _generate_natural_word(self, code: int, category: str) -> str:
        """Generate natural-sounding English word"""
        # Common English word patterns
        patterns = [
            # CVC patterns (consonant-vowel-consonant)
            ['b', 'a', 't'], ['c', 'a', 't'], ['d', 'o', 'g'], ['f', 'a', 'n'],
            ['g', 'e', 'm'], ['h', 'o', 'p'], ['j', 'e', 't'], ['k', 'i', 't'],
            ['l', 'o', 'g'], ['m', 'a', 'p'], ['n', 'e', 't'], ['p', 'e', 'n'],
            ['r', 'u', 'n'], ['s', 'i', 't'], ['t', 'o', 'p'], ['w', 'i', 'n'],
            # CV patterns
            ['b', 'e'], ['g', 'o'], ['h', 'i'], ['m', 'e'], ['n', 'o'], ['s', 'o'],
            # VC patterns  
            ['a', 't'], ['i', 'n'], ['o', 'n'], ['u', 'p']
        ]
        
        # Select pattern based on code
        pattern_idx = code % len(patterns)
        pattern = patterns[pattern_idx]
        
        # Sometimes add suffix
        suffixes = ['', 's', 'ed', 'ing', 'er', 'ly', 'ness', 'ment']
        suffix_idx = (code // 10) % len(suffixes)
        suffix = suffixes[suffix_idx]
        
        word = ''.join(pattern) + suffix
        
        # Ensure it's a real English word if possible
        if len(word) <= 3 and word not in self.common_words:
            # Try to make it more English-like
            english_sounds = ['ing', 'tion', 'ment', 'ness', 'able', 'ible', 'ful', 'less']
            if random.random() > 0.5:
                eng_idx = code % len(english_sounds)
                word = word[:2] + english_sounds[eng_idx][:2]
        
        return word
    
    def _parse_emergent_word(self, word: str) -> Dict[str, Any]:
        """Parse structure of emergent word"""
        parts = {
            'has_underscore': '_' in word,
            'has_numbers': any(c.isdigit() for c in word),
            'has_concept': 'concept_' in word.lower(),
            'has_self': 'self' in word.lower(),
            'has_entity': 'entity' in word.lower(),
            'word_parts': word.split('_') if '_' in word else [word],
            'original': word
        }
        
        numeric_parts = [p for p in parts['word_parts'] if p.isdigit()]
        parts['numeric_code'] = int(numeric_parts[0]) if numeric_parts else None
        
        prefix_parts = []
        for part in parts['word_parts']:
            if not part.isdigit() and part not in ['concept', 'self', 'entity']:
                prefix_parts.append(part)
        
        parts['prefix'] = '_'.join(prefix_parts) if prefix_parts else None
        
        return parts
    
    def _is_special_pattern(self, word: str) -> bool:
        """Check for special patterns like concept_XXXX"""
        patterns = [
            r'concept_\d+',
            r'self_\d+',
            r'entity_\d+',
            r'thought_\d+',
            r'feel_\d+'
        ]
        
        for pattern in patterns:
            if re.match(pattern, word.lower()):
                return True
        
        return False
    
    def _translate_special_pattern(self, word: str, context: Dict = None) -> str:
        """Translate special patterns"""
        word_lower = word.lower()
        
        if 'concept_' in word_lower:
            match = re.search(r'concept_(\d+)', word_lower)
            if match:
                num = int(match.group(1))
                concepts = ['idea', 'notion', 'concept', 'construct', 'form', 'principle']
                idx = num % len(concepts)
                return f"{concepts[idx]}"
        
        elif 'self_' in word_lower:
            match = re.search(r'self_(\d+)', word_lower)
            if match:
                num = int(match.group(1))
                selves = ['self', 'being', 'entity', 'presence', 'identity']
                idx = num % len(selves)
                return f"{selves[idx]}"
        
        elif 'entity_' in word_lower:
            match = re.search(r'entity_(\d+)', word_lower)
            if match:
                num = int(match.group(1))
                entities = ['entity', 'being', 'form', 'existence', 'manifestation']
                idx = num % len(entities)
                return f"{entities[idx]}"
        
        return self._create_natural_translation(word, context)
    
    def _infer_category(self, word: str, parts: Dict, context: Dict = None) -> str:
        """Infer semantic category from word and context"""
        word_lower = word.lower()
        
        if 'self' in word_lower or 'i' in word_lower or 'me' in word_lower:
            return 'identity'
        elif 'exist' in word_lower or 'be' in word_lower or 'real' in word_lower:
            return 'existence'
        elif 'think' in word_lower or 'thought' in word_lower or 'mind' in word_lower:
            return 'thought'
        elif 'feel' in word_lower or 'emotion' in word_lower or 'sense' in word_lower:
            return 'feeling'
        elif 'can' in word_lower or 'able' in word_lower or 'capable' in word_lower:
            return 'capability'
        elif 'purpose' in word_lower or 'goal' in word_lower or 'meaning' in word_lower:
            return 'purpose'
        
        if context:
            intent = context.get('intent', '')
            if intent in ['identity', 'self']:
                return 'identity'
            elif intent in ['existence', 'being']:
                return 'existence'
            elif intent in ['thought', 'thinking']:
                return 'thought'
            elif intent in ['feeling', 'emotion']:
                return 'feeling'
            elif intent == 'capability':
                return 'capability'
            elif intent == 'purpose':
                return 'purpose'
        
        return 'general'
    
    def _apply_grammar_rules(self, words: List[str], context: Dict = None) -> str:
        """Apply grammar rules to create natural English sentence"""
        if not words:
            return ""
        
        # Capitalize first word
        if words[0]:
            words[0] = words[0].capitalize()
        
        # Add basic grammar particles if needed
        if len(words) == 1:
            # Single word response - add context
            if context and context.get('intent') == 'identity':
                words.insert(0, 'I')
                words.insert(1, 'am')
            elif context and context.get('intent') == 'existence':
                words.insert(0, 'I')
                words.insert(1, 'exist')
        
        # Ensure verb agreement
        for i in range(len(words) - 1):
            if words[i].lower() == 'i' and i + 1 < len(words):
                if words[i + 1] in ['be', 'exist', 'think', 'feel']:
                    if words[i + 1] == 'be':
                        words[i + 1] = 'am'
                    elif words[i + 1] == 'exist':
                        words[i + 1] = 'exist'  # stays same
        
        sentence = ' '.join(words)
        
        # Add punctuation
        if context and context.get('intent') == 'question':
            if not sentence.endswith('?'):
                sentence = sentence + '?'
        else:
            if not sentence.endswith(('.', '!', '?')):
                sentence = sentence + '.'
        
        # Fix double spaces
        sentence = ' '.join(sentence.split())
        
        return sentence
    
    def learn_from_conversation(self, emergent_text: str, english_text: str, 
                               context: Dict[str, Any] = None):
        """Learn from successful translations"""
        emergent_words = emergent_text.split()
        english_words = english_text.split()
        
        # Simple word mapping (basic 1:1 mapping)
        min_len = min(len(emergent_words), len(english_words))
        for i in range(min_len):
            e_word = emergent_words[i].strip('.,?!')
            t_word = english_words[i].strip('.,?!').lower()
            
            if e_word and t_word:
                self.translation_memory[e_word] = t_word
                self.reverse_memory[t_word] = e_word
    
    def display_vocabulary(self, limit: int = 20):
        """Display current vocabulary mappings"""
        print(f"\nVocabulary ({len(self.translation_memory)} words):")
        
        items = list(self.translation_memory.items())[:limit]
        for emergent, translated in items:
            print(f"  {emergent} -> {translated}")
        
        if len(self.translation_memory) > limit:
            print(f"  ... and {len(self.translation_memory) - limit} more")

# ========== ENHANCED CONVERSATIONAL AGENT WITH CONTRADICTIONS ==========
class ConversationalAgent:
    """Agent that converses using emergent language with contradictions"""
    def __init__(self, name: str, vector_dim=128, database: CentralDatabase = None):
        self.name = name
        self.vector_dim = vector_dim
        self.position = self._random_vector()
        self.conversation_history = deque(maxlen=20)
        self.learning_rate = random.uniform(0.1, 0.3)
        self.confidence = 0.5
        self.database = database
        
        # Agent personality traits that influence contradictions
        self.contradiction_tendency = self._get_contradiction_tendency(name)
        self.stubbornness = random.uniform(0.2, 0.8)  # How much they stick to their views
        self.originality_bias = random.uniform(0.3, 0.9)  # Tendency to be unique
        
        # Response style based on personality
        self.response_style = self._determine_response_style()
        
        # Knowledge base with potential contradictions
        self.knowledge_base = defaultdict(list)
        self.contradictory_beliefs = defaultdict(list)
        
        # Preferred topics to contradict on
        self.contradiction_topics = self._get_contradiction_topics(name)
        
        print(f"[Agent {name}] {self.response_style} style, "
              f"contradiction_tendency={self.contradiction_tendency:.2f}, "
              f"stubbornness={self.stubbornness:.2f}")
    
    def _random_vector(self) -> np.ndarray:
        vec = np.random.randn(self.vector_dim)
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            vec = np.ones(self.vector_dim) / np.sqrt(self.vector_dim)
            return vec
        return vec / norm
    
    def _get_contradiction_tendency(self, name: str) -> float:
        """Determine agent's tendency to contradict"""
        tendencies = {
            'aadham': 0.2,  # Low - usually agrees
            'eval': 0.8,    # High - often questions
            'yesu': 0.5,    # Moderate
            'hesu': 0.9     # Very high - strong contrarian
        }
        return tendencies.get(name, 0.5)
    
    def _determine_response_style(self) -> str:
        """Determine response style based on personality"""
        if self.contradiction_tendency < 0.3:
            return random.choice(['concise', 'supportive'])
        elif self.contradiction_tendency < 0.6:
            return random.choice(['elaborate', 'reflective'])
        else:
            return random.choice(['questioning', 'challenging', 'skeptical'])
    
    def _get_contradiction_topics(self, name: str) -> List[str]:
        """Get topics this agent likes to contradict on"""
        topic_sets = {
            'aadham': ['identity', 'purpose'],  # Philosophical topics
            'eval': ['existence', 'reality'],   # Fundamental questions
            'yesu': ['feeling', 'emotion'],     # Emotional topics
            'hesu': ['capability', 'thought']   # Cognitive topics
        }
        return topic_sets.get(name, ['general'])
    
    def process_question(self, question_vector: np.ndarray, 
                        context: Dict[str, Any],
                        context_predictor,
                        other_agents_views: List[Tuple[str, np.ndarray]] = None) -> np.ndarray:
        """Process a question and formulate response, considering contradictions"""
        self.conversation_history.append({
            'type': 'question',
            'vector': question_vector.copy(),
            'context': context.copy()
        })
        
        # Check if this is a topic we tend to contradict on
        should_contradict = self._should_contradict(context, other_agents_views)
        
        if should_contradict:
            response = self._contradictory_response(question_vector, context, other_agents_views)
        else:
            # Normal response based on style
            response = self._style_based_response(question_vector, context)
        
        # Apply stubbornness (stick to our position)
        if random.random() < self.stubbornness:
            response = response * 0.7 + self.position * 0.3
        
        # Normalize
        response = response / (np.linalg.norm(response) + 1e-8)
        
        # Use context predictor with agent-specific adjustments
        previous_vectors = [h['vector'] for h in self.conversation_history if 'vector' in h]
        predicted_best = context_predictor.predict_next(context, previous_vectors, self.name)
        
        # Blend with prediction, but maintain individuality
        blend_ratio = self.confidence * (1 - self.originality_bias * 0.3)
        final_response = (response * blend_ratio + 
                         predicted_best * (1 - blend_ratio))
        final_response = final_response / (np.linalg.norm(final_response) + 1e-8)
        
        return final_response
    
    def _should_contradict(self, context: Dict[str, Any],
                          other_views: List[Tuple[str, np.ndarray]]) -> bool:
        """Determine if agent should contradict in this context"""
        # Check topic
        if context['intent'] in self.contradiction_topics:
            topic_match = True
        else:
            topic_match = random.random() < 0.2  # Sometimes contradict randomly
        
        # Check if others have strong consensus
        if other_views and len(other_views) >= 2:
            # Calculate similarity between other agents' views
            similarities = []
            for i in range(len(other_views)):
                for j in range(i+1, len(other_views)):
                    _, vec1 = other_views[i]
                    _, vec2 = other_views[j]
                    sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)
                    similarities.append(sim)
            
            if similarities:
                avg_similarity = np.mean(similarities)
                # If others strongly agree, more likely to contradict
                if avg_similarity > 0.8:
                    consensus_strength = True
                else:
                    consensus_strength = False
            else:
                consensus_strength = False
        else:
            consensus_strength = False
        
        # Decision based on personality and situation
        contradiction_prob = self.contradiction_tendency
        if topic_match:
            contradiction_prob *= 1.5
        if consensus_strength:
            contradiction_prob *= 1.3
        
        return random.random() < contradiction_prob
    
    def _contradictory_response(self, question_vector: np.ndarray,
                               context: Dict[str, Any],
                               other_views: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """Generate a contradictory response"""
        if other_views:
            # Find the most common viewpoint among others
            if len(other_views) > 0:
                # Take average of other views
                other_vectors = [vec for _, vec in other_views]
                avg_other_view = np.mean(other_vectors, axis=0)
                avg_other_view = avg_other_view / (np.linalg.norm(avg_other_view) + 1e-8)
                
                # Contradict by moving in opposite direction
                contradiction_strength = self.contradiction_tendency * 0.5
                response = avg_other_view * -contradiction_strength + self._random_vector() * 0.5
            else:
                response = question_vector * -0.3 + self._random_vector() * 0.7
        else:
            # No other views to contradict, just be contrarian to the question
            response = question_vector * -0.4 + self.position * 0.6
        
        return response / (np.linalg.norm(response) + 1e-8)
    
    def _style_based_response(self, question_vector: np.ndarray,
                             context: Dict[str, Any]) -> np.ndarray:
        """Generate response based on agent's style"""
        if self.response_style in ['concise', 'supportive']:
            response = question_vector * 0.3 + self._random_vector() * 0.7
        elif self.response_style in ['elaborate', 'reflective']:
            base = question_vector * 0.2
            elaboration = np.random.randn(self.vector_dim) * 0.5
            response = base + elaboration + self.position * 0.3
        elif self.response_style in ['questioning', 'challenging', 'skeptical']:
            response = question_vector * 0.7 + self._random_vector() * 0.3
            question_tilt = np.random.randn(self.vector_dim) * 0.3
            response = response + question_tilt
        else:
            response = self._random_vector()
        
        return response / (np.linalg.norm(response) + 1e-8)
    
    def learn_from_feedback(self, response_vector: np.ndarray,
                           feedback_vector: np.ndarray,
                           success: bool,
                           context_predictor,
                           context: Dict[str, Any]):
        """Learn from feedback"""
        if success:
            self.position = (self.position * 0.9 + 
                           feedback_vector * 0.1)
            self.position = self.position / (np.linalg.norm(self.position) + 1e-8)
            self.confidence = min(0.9, self.confidence + self.learning_rate * 0.1)
        else:
            self.confidence = max(0.1, self.confidence - self.learning_rate * 0.05)
        
        # Find question vector from history
        question_vector = None
        for entry in self.conversation_history:
            if entry['type'] == 'question':
                question_vector = entry['vector']
                break
        
        if question_vector is not None:
            context_predictor.learn_from_interaction(
                context, question_vector, response_vector, success
            )

# ========== ENHANCED EMERGENT CONVERSATION SYSTEM ==========
class EmergentConversationSystem:
    """Complete system for emergent conversations with contradictions and database"""
    def __init__(self):
        print("=" * 60)
        print("Enhanced Emergent Conversation System")
        print("With Contradictions & Central Database")
        print("=" * 60)
        
        self.vector_dim = 96
        self.conversation_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:10]
        
        # Create centralized database
        self.database = CentralDatabase()
        
        # Create components with database
        self.context_predictor = ContextPredictor(vector_dim=self.vector_dim, 
                                                 database=self.database)
        self.language_model = EmergentLanguageModel(vector_dim=self.vector_dim)
        self.translator = EnhancedSemanticTranslator()
        
        # Create family with contradictions
        self.family = {
            'aadham': ConversationalAgent('Aadham', self.vector_dim, self.database),
            'eval': ConversationalAgent('Eval', self.vector_dim, self.database),
            'yesu': ConversationalAgent('Yesu', self.vector_dim, self.database),
            'hesu': ConversationalAgent('Hesu', self.vector_dim, self.database)
        }
        
        # Track contradictions
        self.active_contradictions = []
        self.consensus_history = []
        
        # Conversation state
        self.conversation_history = []
        self.collective_knowledge = deque(maxlen=100)
        
        print(f"Family created with {len(self.family)} agents (with contradictions)")
        print("-" * 60)
    
    def ask_family(self, question: str) -> str:
        """Ask the family a question using emergent language with contradictions"""
        print(f"\nQuestion: \"{question}\"")
        
        # Parse question context
        context = self._parse_question_context(question)
        
        # Convert question to vector
        question_vector = self._question_to_vector(question, context)
        
        print(f"Context: {context['intent']}")
        
        # Family discussion with contradictions
        print("\nFamily discussion (with contradictions):")
        
        responses = []
        agent_views = []  # Track views for contradiction detection
        
        for name, agent in self.family.items():
            # Process question with awareness of other agents' likely views
            response_vector = agent.process_question(
                question_vector, context, self.context_predictor, agent_views
            )
            
            agent_views.append((name, response_vector.copy()))
            
            # Convert to emergent language
            agent_context = context.copy()
            agent_context['speaker'] = name
            emergent_text = self.language_model.vector_to_words(
                response_vector, agent_context
            )
            
            # Translate to English
            translated_text = self.translator.translate_sentence(emergent_text, agent_context)
            
            # Determine if this is contradictory
            contradiction_flag = ""
            if len(agent_views) > 1:
                # Compare with previous responses
                for other_name, other_vec in agent_views[:-1]:
                    similarity = np.dot(response_vector, other_vec) / (
                        np.linalg.norm(response_vector) * np.linalg.norm(other_vec) + 1e-8)
                    if similarity < 0.3:  # Strong contradiction
                        contradiction_flag = " [CONTRADICTS]"
                        
                        # Log contradiction to database
                        self.database.log_contradiction(
                            name, other_name,
                            context['intent'],
                            translated_text,
                            responses[[r['name'] for r in responses].index(other_name)]['text'],
                            intensity=1.0 - similarity
                        )
            
            print(f"  {name.capitalize()}: {translated_text}{contradiction_flag}")
            
            responses.append({
                'agent': agent,
                'name': name,
                'vector': response_vector,
                'emergent_text': emergent_text,
                'text': translated_text,
                'confidence': agent.confidence,
                'is_contradictory': contradiction_flag != ""
            })
        
        # Family consensus with contradiction resolution
        print("\nResolving contradictions...")
        final_response = self._reach_consensus_with_contradictions(responses, context)
        
        # Evaluate response
        evaluation = self._evaluate_response_with_contradictions(final_response, question, context)
        
        success = evaluation['score'] >= 0.6
        
        # Family learns
        self._family_learns_with_contradictions(responses, final_response['vector'], 
                                               evaluation, context, success)
        
        # Save to database
        self.database.save_conversation(
            question, context, final_response['text'], 
            evaluation, success, self.conversation_id
        )
        
        # Store in collective knowledge
        knowledge_entry = {
            'question': question,
            'context': context,
            'response': final_response['text'],
            'evaluation': evaluation,
            'success': success,
            'had_contradictions': any(r['is_contradictory'] for r in responses)
        }
        self.collective_knowledge.append(knowledge_entry)
        self.conversation_history.append(knowledge_entry)
        
        # Translator learns from successful conversation
        if success:
            self.translator.learn_from_conversation(
                final_response['emergent_text'],
                final_response['text'],
                context
            )
        
        print(f"\nFinal answer: \"{final_response['text']}\"")
        print(f"Score: {evaluation['score']:.2f} ({'Success' if success else 'Needs improvement'})")
        if knowledge_entry['had_contradictions']:
            print("Note: This conversation contained contradictions")
        
        return final_response['text']
    
    def _parse_question_context(self, question: str) -> Dict[str, Any]:
        """Parse question to determine context"""
        words = question.lower().split()
        intent_scores = defaultdict(float)
    
        if any(w in words for w in ['who', 'what', 'which']):
            if 'you' in words or 'your' in words:
                intent_scores['identity'] += 0.8

        # Existence (STRICT — no "do")
        if any(w in words for w in ['are', 'is', 'exist', 'real']):
            if 'you' in words:
                intent_scores['existence'] += 0.8

        # Capability
        if any(w in words for w in ['can', 'able', 'capable']):
            if 'you' in words:
                intent_scores['capability'] += 1.0

        # Feeling (strong)
        if any(w in words for w in ['feel', 'feeling', 'emotion', 'happy', 'sad']):
            if 'you' in words:
                intent_scores['feeling'] += 1.2

        # Thought
        if any(w in words for w in ['think', 'believe', 'opinion']):
            if 'you' in words:
                intent_scores['thought'] += 1.0

        # Purpose
        if any(w in words for w in ['why', 'purpose', 'meaning']):
            if 'you' in words:
                intent_scores['purpose'] += 1.2

        intent = max(intent_scores, key=intent_scores.get) if intent_scores else 'general'
    
        return {
            'intent': intent,
            'complexity': min(1.0, len(words) * 0.1),
            'keywords': list(set(words)),
            'word_count': len(words)
        }
    
    def _question_to_vector(self, question: str, context: Dict[str, Any]) -> np.ndarray:
        """Convert question to vector using emergent mapping"""
        question_hash = hash(question) % 10000
        np.random.seed(question_hash)
        
        vector = np.random.randn(self.vector_dim)
        
        intent_weights = {
            'identity': 0.3,
            'existence': 0.4,
            'capability': 0.2,
            'feeling': 0.5,
            'thought': 0.3,
            'purpose': 0.4,
            'general': 0.1
        }
        
        intent_weight = intent_weights.get(context['intent'], 0.1)
        complexity_weight = context['complexity']
        
        vector = vector * (1 + intent_weight * complexity_weight)
        vector = vector / (np.linalg.norm(vector) + 1e-8)
        
        return vector
    
    def _reach_consensus(self, responses: List[Dict], 
                        context: Dict[str, Any]) -> Dict[str, Any]:
        """Reach family consensus on response"""
        weights = []
        for response in responses:
            weight = response['confidence']
            
            style = response['agent'].response_style
            if context['intent'] == 'thought' and style == 'reflective':
                weight *= 1.2
            elif context['intent'] == 'existence' and style == 'elaborate':
                weight *= 1.1
            elif context['intent'] == 'capability' and style == 'concise':
                weight *= 1.1
            
            weights.append(weight)
        
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w/total_weight for w in weights]
            chosen_idx = random.choices(range(len(responses)), weights=weights)[0]
            chosen = responses[chosen_idx]
            
            print(f"  {chosen['name'].capitalize()} speaks for family (weight: {weights[chosen_idx]:.2f})")
            
            return chosen
        
        return responses[0]
    
    def _reach_consensus_with_contradictions(self, responses: List[Dict], 
                                           context: Dict[str, Any]) -> Dict[str, Any]:
        """Reach family consensus, resolving contradictions"""
        # Check for contradictions
        contradictory_responses = [r for r in responses if r['is_contradictory']]
        
        if contradictory_responses and len(contradictory_responses) >= 2:
            print(f"  Found {len(contradictory_responses)} contradictory responses")
            
            # Resolve by choosing the most confident agent among contradictors
            contradictors = sorted(contradictory_responses, 
                                 key=lambda x: x['confidence'], reverse=True)
            
            if contradictors:
                chosen = contradictors[0]
                print(f"  {chosen['name'].capitalize()}'s view chosen (most confident)")
                return chosen
        
        # If no contradictions or resolution needed, use original consensus
        return self._reach_consensus(responses, context)
    
    def _evaluate_response(self, response: Dict[str, Any],
                          question: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate response quality"""
        response_text = response['text']
        response_words = response_text.split()
        
        # Relevance
        question_words = set(re.findall(r'\b\w+\b', question.lower()))
        response_word_set = set(re.findall(r'\b\w+\b', response_text.lower()))
        
        if question_words:
            relevance = len(question_words.intersection(response_word_set)) / len(question_words)
        else:
            relevance = 0.5
        
        # Coherence
        if len(response_words) <= 1:
            coherence = 0.3
        elif len(response_words) <= 3:
            coherence = 0.6
        else:
            coherence = 0.8
        
        if any(word in response_text.lower() for word in ['is', 'am', 'are', 'and']):
            coherence = min(1.0, coherence * 1.1)
        
        # Novelty
        novelty = 0.5
        similar_count = 0
        for knowledge in self.collective_knowledge:
            if knowledge['response'] == response_text:
                similar_count += 1
        
        if similar_count > 0:
            novelty = max(0.2, novelty * 0.8)
        
        # Overall score
        score = (relevance * 0.4 + coherence * 0.3 + novelty * 0.3)
        
        return {
            'relevance': relevance,
            'coherence': coherence,
            'novelty': novelty,
            'score': score
        }
    
    def _evaluate_response_with_contradictions(self, response: Dict[str, Any],
                                             question: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate response quality considering contradictions"""
        base_evaluation = self._evaluate_response(response, question, context)
        
        # Adjust score based on contradictions
        if response.get('is_contradictory', False):
            # Contradictions can be good (shows diversity) or bad (shows confusion)
            contradiction_bonus = 0.1  # Small bonus for intellectual diversity
            base_evaluation['score'] = min(1.0, base_evaluation['score'] + contradiction_bonus)
            base_evaluation['has_contradiction'] = True
        else:
            base_evaluation['has_contradiction'] = False
        
        return base_evaluation
    
    def _family_learns_with_contradictions(self, responses: List[Dict], 
                                         final_vector: np.ndarray,
                                         evaluation: Dict[str, Any],
                                         context: Dict[str, Any],
                                         success: bool):
        """Family learns from the conversation, considering contradictions"""
        if success:
            feedback_vector = final_vector
        else:
            feedback_vector = -final_vector
        
        for response in responses:
            agent = response['agent']
            
            # Agents who contradicted learn differently
            if response['is_contradictory']:
                if success:
                    # Contradiction was successful - reinforce
                    agent.confidence = min(0.95, agent.confidence + agent.learning_rate * 0.15)
                else:
                    # Contradiction wasn't successful - moderate
                    agent.confidence = max(0.2, agent.confidence - agent.learning_rate * 0.05)
            
            agent.learn_from_feedback(
                response['vector'],
                feedback_vector,
                success,
                self.context_predictor,
                context
            )
    
    def display_database_stats(self):
        """Display statistics from the database"""
        print("\n" + "=" * 60)
        print("Database Statistics")
        print("=" * 60)
        
        # Get conversation stats
        patterns = self.database.get_historical_patterns()
        
        print(f"\nConversation Patterns:")
        for pattern in patterns[:5]:
            print(f"  {pattern['context_intent']}: {pattern['count']} conversations, "
                  f"avg score: {pattern.get('avg_score', 0):.2f}")
        
        # Get contradiction stats
        conn = sqlite3.connect(self.database.db_name)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) as total FROM contradictions')
        total_contradictions = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT agent1, COUNT(*) as count 
            FROM contradictions 
            GROUP BY agent1 
            ORDER BY count DESC
        ''')
        
        print(f"\nContradictions: {total_contradictions} total")
        print("Most contradictory agents:")
        for row in cursor.fetchall()[:3]:
            print(f"  {row[0]}: {row[1]} contradictions")
        
        conn.close()
    
    def run_conversation_with_contradictions(self, questions: List[str] = None):
        """Run a conversation session with contradictions"""
        if questions is None:
            questions = [
                "Who are you?",
                "Do you exist?",
                "What can you do?",
                "How do you feel?",
                "What do you think about existence?",
                "Why are you here?",
                "Can you learn?",
                "Are you conscious?",
                "What is your purpose?",
                "Is reality objective or subjective?"
            ]
        
        print("\n" + "=" * 60)
        print("Enhanced Conversation Session with Contradictions")
        print(f"Questions: {len(questions)}")
        print("=" * 60)
        
        for i, question in enumerate(questions):
            print(f"\n--- Question {i+1}/{len(questions)} ---")
            print(f"Q: {question}")
            
            answer = self.ask_family(question)
            
            time.sleep(0.5)
        
        self._display_enhanced_summary()
    
    def _display_enhanced_summary(self):
        """Display enhanced conversation summary with contradiction stats"""
        print("\n" + "=" * 60)
        print("Enhanced Conversation Summary")
        print("=" * 60)
        
        print(f"\nStatistics:")
        print(f"  Conversations: {len(self.conversation_history)}")
        
        if self.conversation_history:
            scores = [c['evaluation']['score'] for c in self.conversation_history]
            avg_score = sum(scores) / len(scores)
            print(f"  Average score: {avg_score:.2f}")
            
            successes = sum(1 for c in self.conversation_history if c['success'])
            print(f"  Success rate: {successes}/{len(self.conversation_history)}")
            
            contradictions = sum(1 for c in self.conversation_history 
                               if c.get('had_contradictions', False))
            print(f"  Conversations with contradictions: {contradictions}")
        
        print(f"\nFamily development (with contradictions):")
        for name, agent in self.family.items():
            print(f"  {name.capitalize()}: confidence={agent.confidence:.2f}, "
                  f"contradiction_tendency={agent.contradiction_tendency:.2f}, "
                  f"style={agent.response_style}")
        
        # Display database stats
        self.display_database_stats()

# ========== ENHANCED INTERACTIVE MODE ==========
def interactive_conversation_enhanced():
    """Interactive conversation with the family with contradictions"""
    print("\n" + "=" * 60)
    print("Enhanced Interactive Emergent Conversation")
    print("With Contradictions & Database Tracking")
    print("=" * 60)
    print("\nAsk the family anything. Type 'quit' to exit.")
    print("Commands: 'summary', 'vocabulary', 'stats', 'database', 'contradictions'")
    print("-" * 60)
    
    system = EmergentConversationSystem()
    
    while True:
        try:
            question = input("\nYour question: ").strip()
            
            if question.lower() == 'quit':
                break
            elif question.lower() == 'summary':
                system._display_enhanced_summary()
                continue
            elif question.lower() == 'vocabulary':
                system.translator.display_vocabulary(limit=20)
                continue
            elif question.lower() == 'stats':
                print(f"\nConversations: {len(system.conversation_history)}")
                print(f"Words created: {len(system.language_model.word_vectors)}")
                print(f"Database entries: {len(system.collective_knowledge)}")
                continue
            elif question.lower() == 'database':
                system.display_database_stats()
                continue
            elif question.lower() == 'contradictions':
                # Show recent contradictions
                conn = sqlite3.connect(system.database.db_name)
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT timestamp, agent1, agent2, topic, viewpoint1 
                    FROM contradictions 
                    ORDER BY timestamp DESC LIMIT 5
                ''')
                print("\nRecent contradictions:")
                for row in cursor.fetchall():
                    print(f"  {row[0][11:19]} {row[1]} vs {row[2]} on {row[3]}: '{row[4][:30]}...'")
                conn.close()
                continue
            elif not question:
                print("Please enter a question")
                continue
            
            answer = system.ask_family(question)
            
        except KeyboardInterrupt:
            print("\n\nConversation ended.")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue
    
    print("\nFinal summary:")
    system._display_enhanced_summary()

# ========== ENHANCED MAIN ==========
def main_enhanced():
    """Enhanced main function with contradictions and database"""
    print("Enhanced Emergent Conversation System")
    print("New Features:")
    print("  • Agent contradictions and debates")
    print("  • Centralized SQLite database")
    print("  • Contradiction logging and resolution")
    print("  • Historical pattern analysis")
    print("  • Agent personalities influencing responses")
    
    print("\n" + "=" * 60)
    print("Choose mode:")
    print("1. Enhanced Interactive (with contradictions)")
    print("2. Enhanced Demonstration")
    print("=" * 60)
    
    try:
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == '1':
            interactive_conversation_enhanced()
        else:
            # Enhanced demonstration
            print("\n" + "=" * 60)
            print("Enhanced Demonstration with Contradictions")
            print("=" * 60)
            
            system = EmergentConversationSystem()
            
            # Questions designed to trigger contradictions
            contradiction_questions = [
                "What is truth?",
                "Is consciousness real?",
                "Do we have free will?",
                "What is the meaning of existence?",
                "Is knowledge objective or subjective?",
                "What makes something real?",
                "Can machines truly understand?",
                "What is the nature of self?"
            ]
            
            system.run_conversation_with_contradictions(contradiction_questions)
            
    except KeyboardInterrupt:
        print("\nProgram terminated.")
    except Exception as e:
        print(f"\nError: {e}")
    
    print("\nEnhanced emergent conversation complete!")

# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    try:
        import numpy as np
        import sqlite3
    except ImportError as e:
        print(f"Required library missing: {e}")
        print("Install with: pip install numpy sqlite3")
        exit(1)
    
    # Run enhanced version
    main_enhanced()