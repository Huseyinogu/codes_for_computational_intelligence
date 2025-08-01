# ---------------------------------------------
# Adaptive Mutation Rate - Evolutionary Art
# ---------------------------------------------

import cv2
import numpy as np
import random
from copy import deepcopy
from datetime import datetime

def compute_ssim(img1, img2):
    c1, c2 = 6.5025, 58.5225
    ssim_total = 0.0
    x_uint = img1.astype(np.uint8)
    y_uint = img2.astype(np.uint8)
    for ch in range(3):
        x = x_uint[:, :, ch].flatten().astype(np.float32)
        y = y_uint[:, :, ch].flatten().astype(np.float32)
        mu_x, mu_y = x.mean(), y.mean()
        sigma_x = ((x - mu_x)**2).mean()
        sigma_y = ((y - mu_y)**2).mean()
        sigma_xy = ((x - mu_x)*(y - mu_y)).mean()
        num = (2*mu_x*mu_y + c1) * (2*sigma_xy + c2)
        den = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
        ssim_total += num / den
    return ssim_total / 3

class TriangleArt:
    def __init__(self, num_triangles, img_size):
        self.num_triangles = num_triangles
        self.img_size = img_size
        self.genes = self._initialize_genes()

    def _initialize_genes(self):
        return [self._random_triangle() for _ in range(self.num_triangles)]

    def _random_triangle(self):
        triangle = {
            "points": np.random.randint(0, self.img_size, (3, 2)),
            "color": np.random.randint(0, 256, 4)
        }
        return triangle

    def render(self):
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        overlay = canvas.copy()
        for triangle in self.genes:
            pts = np.array(triangle["points"], np.int32)
            pts = pts.reshape((-1, 1, 2))
            color = triangle["color"]
            mask = np.zeros_like(canvas, dtype=np.uint8)
            cv2.fillPoly(mask, [pts], (int(color[0]), int(color[1]), int(color[2])))
            alpha = color[3] / 255.0
            overlay = cv2.addWeighted(mask, alpha, overlay, 1 - alpha, 0)
        return overlay

    def mutate(self, mutation_rate):
        for triangle in self.genes:
            if random.random() < mutation_rate:
                triangle["points"] = np.random.randint(0, self.img_size, (3, 2))
            if random.random() < mutation_rate:
                triangle["color"] = np.random.randint(0, 256, 4)

    def crossover(self, other):
        child = TriangleArt(self.num_triangles, self.img_size)
        for i in range(self.num_triangles):
            child.genes[i] = deepcopy(random.choice([self.genes[i], other.genes[i]]))
        return child

def evolve(target_path, generations=5000, population_size=30, mutation_rate=0.1):
    target = cv2.imread(target_path)
    target = cv2.resize(target, (128, 128))
    population = [TriangleArt(num_triangles=150, img_size=128) for _ in range(population_size)]
    best_score = -float("inf")
    mutation_change = 0.01

    for generation in range(generations):
        rendered_images = [individual.render() for individual in population]
        scores = [compute_ssim(img, target) for img in rendered_images]
        best_index = np.argmax(scores)

        if scores[best_index] > best_score:
            best_score = scores[best_index]
            mutation_rate = max(0.01, mutation_rate - mutation_change)
        else:
            mutation_rate = min(0.5, mutation_rate + mutation_change)

        new_population = [deepcopy(population[best_index])]
        while len(new_population) < population_size:
            parent1, parent2 = random.choices(population, k=2)
            child = parent1.crossover(parent2)
            child.mutate(mutation_rate)
            new_population.append(child)
        population = new_population

    final_image = population[0].render()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(f"adaptive_result_{timestamp}.png", final_image)
    print(f"Best SSIM: {best_score}")


  


# ---------------------------------------------
# Weighted Crossover - Evolutionary Art
# ---------------------------------------------


class TriangleArtWeighted:
    def __init__(self, num_triangles, img_size):
        self.num_triangles = num_triangles
        self.img_size = img_size
        self.genes = [self.random_triangle() for _ in range(num_triangles)]

    def random_triangle(self):
        return {
            "points": np.random.randint(0, self.img_size, (3, 2)),
            "color": np.random.randint(0, 256, 4)
        }

    def render(self):
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        overlay = canvas.copy()
        for triangle in self.genes:
            pts = np.array(triangle["points"], np.int32).reshape((-1, 1, 2))
            color = triangle["color"]
            mask = np.zeros_like(canvas, dtype=np.uint8)
            cv2.fillPoly(mask, [pts], (int(color[0]), int(color[1]), int(color[2])))
            alpha = color[3] / 255.0
            overlay = cv2.addWeighted(mask, alpha, overlay, 1 - alpha, 0)
        return overlay

    def mutate(self, rate):
        for triangle in self.genes:
            if random.random() < rate:
                triangle["points"] = np.random.randint(0, self.img_size, (3, 2))
            if random.random() < rate:
                triangle["color"] = np.random.randint(0, 256, 4)

    def weighted_crossover(self, other, weight_self):
        child = TriangleArtWeighted(self.num_triangles, self.img_size)
        for i in range(self.num_triangles):
            if random.random() < weight_self:
                child.genes[i] = deepcopy(self.genes[i])
            else:
                child.genes[i] = deepcopy(other.genes[i])
        return child

def evolve_weighted(target_path, generations=5000, pop_size=30, mutation_rate=0.1):
    target = cv2.imread(target_path)
    target = cv2.resize(target, (128, 128))
    population = [TriangleArtWeighted(num_triangles=150, img_size=128) for _ in range(pop_size)]
    best_score = -1.0

    for gen in range(generations):
        rendered = [ind.render() for ind in population]
        scores = [compute_ssim(img, target) for img in rendered]
        best_idx = np.argmax(scores)
        best_score = max(best_score, scores[best_idx])

        weights = [(score / sum(scores)) for score in scores]
        new_population = [deepcopy(population[best_idx])]

        while len(new_population) < pop_size:
            parents = random.choices(population, weights=weights, k=2)
            weight_self = scores[population.index(parents[0])] / (scores[population.index(parents[0])] + scores[population.index(parents[1])])
            child = parents[0].weighted_crossover(parents[1], weight_self)
            child.mutate(mutation_rate)
            new_population.append(child)
        population = new_population

    final_image = population[0].render()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(f"weighted_result_{timestamp}.png", final_image)
    print(f"Best SSIM: {best_score}")


  


# ---------------------------------------------
# Diversity Injection - Evolutionary Art
# ---------------------------------------------


class TriangleArtDiverse:
    def __init__(self, num_triangles, img_size):
        self.num_triangles = num_triangles
        self.img_size = img_size
        self.genes = [self.random_triangle() for _ in range(num_triangles)]

    def random_triangle(self):
        return {
            "points": np.random.randint(0, self.img_size, (3, 2)),
            "color": np.random.randint(0, 256, 4)
        }

    def render(self):
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        overlay = canvas.copy()
        for triangle in self.genes:
            pts = np.array(triangle["points"], np.int32).reshape((-1, 1, 2))
            color = triangle["color"]
            mask = np.zeros_like(canvas, dtype=np.uint8)
            cv2.fillPoly(mask, [pts], (int(color[0]), int(color[1]), int(color[2])))
            alpha = color[3] / 255.0
            overlay = cv2.addWeighted(mask, alpha, overlay, 1 - alpha, 0)
        return overlay

    def mutate(self, rate):
        for triangle in self.genes:
            if random.random() < rate:
                triangle["points"] = np.random.randint(0, self.img_size, (3, 2))
            if random.random() < rate:
                triangle["color"] = np.random.randint(0, 256, 4)

    def crossover(self, other):
        child = TriangleArtDiverse(self.num_triangles, self.img_size)
        for i in range(self.num_triangles):
            child.genes[i] = deepcopy(random.choice([self.genes[i], other.genes[i]]))
        return child

def evolve_diverse(target_path, generations=5000, pop_size=30, mutation_rate=0.1, inject_rate=0.1):
    target = cv2.imread(target_path)
    target = cv2.resize(target, (128, 128))
    population = [TriangleArtDiverse(num_triangles=150, img_size=128) for _ in range(pop_size)]
    best_score = -1.0

    for gen in range(generations):
        rendered = [ind.render() for ind in population]
        scores = [compute_ssim(img, target) for img in rendered]
        best_idx = np.argmax(scores)
        best_score = max(best_score, scores[best_idx])

        new_population = [deepcopy(population[best_idx])]
        while len(new_population) < pop_size:
            if random.random() < inject_rate:
                new_population.append(TriangleArtDiverse(num_triangles=150, img_size=128))
            else:
                parent1, parent2 = random.choices(population, k=2)
                child = parent1.crossover(parent2)
                child.mutate(mutation_rate)
                new_population.append(child)
        population = new_population

    final_image = population[0].render()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(f"diverse_result_{timestamp}.png", final_image)
    print(f"Best SSIM: {best_score}")

