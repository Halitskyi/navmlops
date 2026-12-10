import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold


class DataService:
    """Сервіс автоматизованої Data-Centric підготовки навчальних вибірок."""

    @staticmethod
    def _compute_dhash(image: np.ndarray, hash_size: int = 8) -> np.ndarray:
        """Обчислення 64-бітного градієнтного перцептивного хешу (dHash) зображення."""
        if image.dtype != np.uint8:
            img_uint8 = np.clip(image * 255.0 if image.max() <= 1.0 else image, 0, 255).astype(np.uint8)
        else:
            img_uint8 = image

        pil_img = Image.fromarray(img_uint8).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(pil_img, dtype=np.int16)
        diff = pixels[:, 1:] > pixels[:, :-1]
        return diff.flatten()

    def deduplicate_phash(
        self, images: np.ndarray, labels: np.ndarray, tau_d: int = 4
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Видалення дублікатів та майже ідентичних кадрів за відстанню Геммінга <= tau_d.
        Повертає очищені images, labels та масив збережених індексів.
        """
        n_samples = len(images)
        if n_samples == 0:
            return images, labels, np.array([], dtype=np.int64)

        hashes = np.array([self._compute_dhash(img) for img in images])
        keep_indices = []
        kept_hashes = []

        for idx in range(n_samples):
            h = hashes[idx]
            if not kept_hashes:
                keep_indices.append(idx)
                kept_hashes.append(h)
                continue

            distances = np.sum(np.array(kept_hashes) != h, axis=1)
            if np.min(distances) > tau_d:
                keep_indices.append(idx)
                kept_hashes.append(h)

        keep_idx_arr = np.array(keep_indices, dtype=np.int64)
        return images[keep_idx_arr], labels[keep_idx_arr], keep_idx_arr

    @staticmethod
    def _extract_compact_descriptors(images: np.ndarray) -> np.ndarray:
        """Формує легкі просторово-спектральні дескриптори 8x8x3 для швидкого OOF-оцінювання."""
        descriptors = []
        for img in images:
            if img.dtype != np.uint8:
                img_u8 = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
            else:
                img_u8 = img
            small = Image.fromarray(img_u8).resize((8, 8), Image.Resampling.BILINEAR)
            vec = np.asarray(small, dtype=np.float32).flatten() / 255.0
            descriptors.append(vec)
        return np.asarray(descriptors, dtype=np.float32)

    def compute_oof_probabilities(
        self, images: np.ndarray, labels: np.ndarray, n_splits: int = 3, seed: int = 42
    ) -> np.ndarray:
        """
        Обчислює Out-of-Fold (OOF) імовірності класів за допомогою крос-валідації
        для автоматичного виявлення шумових та помилкових міток.
        """
        n_samples = len(images)
        num_cols = int(np.max(labels)) + 1 if n_samples > 0 else 1
        if n_samples < 4 or len(np.unique(labels)) < 2:
            return np.full((n_samples, num_cols), 1.0, dtype=np.float32)

        features = self._extract_compact_descriptors(images)
        unique_classes, counts = np.unique(labels, return_counts=True)
        min_count = int(np.min(counts))
        actual_splits = min(n_splits, n_samples)

        if min_count >= actual_splits and actual_splits >= 2:
            splitter = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
            splits = splitter.split(features, labels)
        else:
            splitter = KFold(n_splits=max(2, actual_splits), shuffle=True, random_state=seed)
            splits = splitter.split(features)

        oof_probs = np.zeros((n_samples, num_cols), dtype=np.float32)
        for train_idx, val_idx in splits:
            y_tr = labels[train_idx]
            if len(np.unique(y_tr)) < 2:
                oof_probs[val_idx, y_tr[0]] = 1.0
                continue

            clf = LogisticRegression(max_iter=200, random_state=seed)
            clf.fit(features[train_idx], y_tr)
            fold_probs = clf.predict_proba(features[val_idx])
            for col_i, cls_label in enumerate(clf.classes_):
                oof_probs[val_idx, int(cls_label)] = fold_probs[:, col_i]

        return oof_probs

    def filter_noisy_labels(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        oof_probs: np.ndarray | None = None,
        tau_l: float = 0.25,
        auto_oof: bool = False,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Фільтрація сумнівних міток: якщо ймовірність призначеного класу
        на Out-of-Fold прогнозі нижча за поріг tau_l, зразок відкидається.
        """
        if len(images) == 0:
            return images, labels

        if oof_probs is None:
            if auto_oof:
                oof_probs = self.compute_oof_probabilities(images, labels, seed=seed)
            else:
                return images, labels

        assigned_probs = oof_probs[np.arange(len(labels)), labels]
        valid_mask = assigned_probs >= tau_l

        # Захист від надмірного видалення (залишаємо щонайменше 70% вибірки)
        if np.mean(valid_mask) < 0.70:
            threshold = np.quantile(assigned_probs, 0.30)
            valid_mask = assigned_probs >= threshold

        return images[valid_mask], labels[valid_mask]

    @staticmethod
    def _augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Виконує випадкове геометричне перетворення (поворот на 90/180/270° або віддзеркалення)."""
        op = int(rng.integers(0, 5))
        if op == 0:
            return np.rot90(img, k=1).copy()
        if op == 1:
            return np.rot90(img, k=2).copy()
        if op == 2:
            return np.rot90(img, k=3).copy()
        if op == 3:
            return img[:, ::-1, ...].copy()
        return img[::-1, :, ...].copy()

    def balance_classes(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        kappa: float = 1.2,
        seed: int = 42,
        augment: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Адаптивне балансування класів відносно медіанної кількості зразків:
        обмежує мажоритарні класи до kappa * median та доповнює міноритарні
        з геометричними аугментаціями.
        """
        if len(images) == 0:
            return images, labels

        rng = np.random.default_rng(seed)
        unique_classes, counts = np.unique(labels, return_counts=True)
        median_count = int(np.median(counts))
        max_cap = max(1, int(median_count * kappa))
        min_floor = max(1, int(median_count / kappa))

        balanced_imgs = []
        balanced_lbls = []

        for cls in unique_classes:
            cls_idx = np.where(labels == cls)[0]
            if len(cls_idx) > max_cap:
                chosen = rng.choice(cls_idx, size=max_cap, replace=False)
                balanced_imgs.append(images[chosen])
                balanced_lbls.append(labels[chosen])
            elif len(cls_idx) < min_floor:
                n_extra = min_floor - len(cls_idx)
                extra_idx = rng.choice(cls_idx, size=n_extra, replace=True)
                if augment:
                    aug_samples = np.array(
                        [self._augment_image(images[idx], rng) for idx in extra_idx],
                        dtype=images.dtype,
                    )
                    cls_imgs = np.concatenate([images[cls_idx], aug_samples], axis=0)
                else:
                    cls_imgs = np.concatenate([images[cls_idx], images[extra_idx]], axis=0)
                cls_lbls = np.full((len(cls_imgs),), cls, dtype=labels.dtype)
                balanced_imgs.append(cls_imgs)
                balanced_lbls.append(cls_lbls)
            else:
                balanced_imgs.append(images[cls_idx])
                balanced_lbls.append(labels[cls_idx])

        all_imgs = np.concatenate(balanced_imgs, axis=0)
        all_lbls = np.concatenate(balanced_lbls, axis=0)
        perm = rng.permutation(len(all_imgs))
        return all_imgs[perm], all_lbls[perm]