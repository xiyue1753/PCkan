"""Classical HPO baselines behind one SearchMethod interface.

All baselines receive ONLY numeric objectives (config + val MSE) — never the
text context given to the LLM (R2#6 fairness condition).

Methods:
  random  — uniform sampling over the joint space
  tpe     — optuna TPESampler
  cmaes   — optuna CmaEsSampler
  hebo    — HEBO (Bayesian optimization, hebo 0.3.6)
  population_evolution — population crossover/mutation baseline
"""
import random as _random

import numpy as np
import optuna
from optuna.samplers import TPESampler, CmaEsSampler

from llm_search_space import (sample_random, validate, SPACE, force_aug_on,
                              optuna_config_from_trial,
                              hebo_space, config_from_hebo_row,
                              pd_row_from_config, DEFAULT_CONFIG)


class RandomSearch:
    name = 'random'

    def __init__(self, seed=0, space=None, base=None, force_aug=False):
        self.rng = _random.Random(seed)
        self.space = space or SPACE
        self.base = dict(base or DEFAULT_CONFIG)
        self.force_aug = force_aug

            

    def propose(self, history):
        cfg = sample_random(self.rng, self.space, self.base)
        return force_aug_on(cfg) if self.force_aug else cfg

    def report(self, config, objective):
        pass


class _OptunaSearch:
    sampler = None

    def __init__(self, seed=0, n_startup=5, space=None, base=None,
                 force_aug=False):
        self.space = space or SPACE
        self.base = dict(base or DEFAULT_CONFIG)
        self.force_aug = force_aug

            
        self.study = optuna.create_study(
            direction='minimize',
            sampler=self.sampler(seed=seed, n_startup_trials=n_startup))
        self._pending = {}

    def _key(self, cfg):
        return tuple(cfg[k] for k in self.space)

    def propose(self, history):
        trial = self.study.ask()
        cfg = optuna_config_from_trial(trial, self.space, self.base)
        if self.force_aug:
            cfg = force_aug_on(cfg)
        self._pending[self._key(cfg)] = trial
        return cfg

    def report(self, config, objective):
        cfg = validate(config)
        trial = self._pending.pop(self._key(cfg))
        self.study.tell(trial, objective)


class TPESearch(_OptunaSearch):
    name = 'tpe'
    sampler = TPESampler

    def __init__(self, seed=0, space=None, base=None, force_aug=False):
        super().__init__(seed=seed, n_startup=5, space=space, base=base,
                         force_aug=force_aug)


class CMAESSearch(_OptunaSearch):
    name = 'cmaes'
    sampler = CmaEsSampler

    def __init__(self, seed=0, space=None, base=None, force_aug=False):
        super().__init__(seed=seed, n_startup=5, space=space, base=base,
                         force_aug=force_aug)


class HEBOSearch:
    name = 'hebo'

    def __init__(self, seed=0, space=None, base=None, force_aug=False):
        from hebo.optimizers.hebo import HEBO
        self.space = space or SPACE
        self.base = dict(base or DEFAULT_CONFIG)
        self.force_aug = force_aug

            
        self.opt = HEBO(hebo_space(self.space), scramble_seed=seed)
        self.n_obs = 0

    def propose(self, history):
        rec = self.opt.suggest(n_suggestions=1)
        cfg = config_from_hebo_row(rec, self.space, self.base)
        return force_aug_on(cfg) if self.force_aug else cfg

    def report(self, config, objective):
        cfg = validate(config)
        row = pd_row_from_config(cfg, self.space)
        self.opt.observe(row, np.array([objective]))
        self.n_obs += 1


class PopulationEvolutionSearch:
    """Population-based evolutionary search with crossover and mutation.
    population of pop_size individuals; each trial either initializes the
    population (uniform random) or creates a child by crossover + mutation
    of the current best and a random parent; fitness replaces the worst.
    """
    name = 'population_evolution'

    def __init__(self, seed=0, pop_size=5, mut_rate=0.3, cross_rate=0.7,
                 space=None, base=None, force_aug=False):
        self.rng = np.random.RandomState(seed)
        self.pop_size = pop_size
        self.mut_rate = mut_rate
        self.cross_rate = cross_rate
        self.space = space or SPACE
        self.base = dict(base or DEFAULT_CONFIG)
        self.force_aug = force_aug

            
        self.pop = []            # list of configs
        self.fitness = []        # aligned val objectives
        self._seed = seed

    def propose(self, history):
        if len(self.pop) < self.pop_size:
            cfg = sample_random(_random.Random(self.rng.randint(0, 2**31)),
                                self.space, self.base)
            if self.force_aug:
                cfg = force_aug_on(cfg)
            self.pop.append(cfg)
            self.fitness.append(float('inf'))
            return cfg
        # child = crossover(best, random parent) + mutation
        best_i = int(np.argmin(self.fitness))
        parent2 = int(self.rng.randint(0, self.pop_size - 1))
        if parent2 >= best_i:
            parent2 += 1
        p1, p2 = self.pop[best_i], self.pop[parent2]
        child = {}
        for k in p1:
            child[k] = p1[k] if self.rng.random() < self.cross_rate else p2[k]
        child = self._mutate(child)
        child = validate(child) or sample_random(space=self.space, base=self.base)
        self.pop.append(child)
        self.fitness.append(float('inf'))
        return child

    def _mutate(self, cfg):
        out = dict(cfg)
        for k, d in self.space.items():
            if self.rng.random() >= self.mut_rate:
                continue
            if d['type'] == 'log_float':
                lo, hi = np.log10(d['lb']), np.log10(d['ub'])
                out[k] = 10 ** self.rng.uniform(lo, hi)
            elif d['type'] == 'float':
                out[k] = self.rng.uniform(d['lb'], d['ub'])
            elif d['type'] == 'int':
                out[k] = int(self.rng.randint(d['lb'], d['ub']))
            elif d['type'] == 'bool':
                out[k] = self.rng.random() < 0.5
            else:  # int_choice / enum
                out[k] = self.rng.choice(d['values'])
        return validate(out) or cfg

    def report(self, config, objective):
        cfg = validate(config)
        if len(self.fitness) > self.pop_size:
            # find the pending child slot
            for i in range(len(self.fitness) - 1, -1, -1):
                if self.fitness[i] == float('inf') and self.pop[i] == cfg:
                    self.fitness[i] = objective
                    break
            else:
                self.fitness[-1] = objective
        else:
            i = len(self.fitness) - 1
            self.fitness[i] = objective
        # prune: keep pop_size best when population full
        while len(self.pop) > self.pop_size:
            worst = int(np.argmax(self.fitness))
            self.pop.pop(worst)
            self.fitness.pop(worst)


BASELINES = {'random': RandomSearch, 'tpe': TPESearch, 'cmaes': CMAESSearch,
             'hebo': HEBOSearch,
             'population_evolution': PopulationEvolutionSearch}


def make_baseline(name, seed=0, space=None, base=None, force_aug=False):
    return BASELINES[name](seed=seed, space=space, base=base,
                           force_aug=force_aug)
