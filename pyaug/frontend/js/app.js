const API_BASE = '';

// Состояние приложения
const state = {
    datasetLoaded: false,
    classes: [],
    selectedAugmentations: [],
    availableAugmentations: []
};

// Категоризация аугментаций
const augmentationCategories = {
    'noise': ['gaussian_noise', 'rayleigh_noise', 'exponential_noise'],
    'filter': ['mean_filter', 'gaussian_filter', 'median_filter'],
    'histogram': ['histogram_equalization', 'statistical_color_correction'],
    'color': ['yiq_transform', 'grayscale', 'binary', 'colorization'],
    'gradient': ['sobel', 'prewitt', 'unsharp_masking'],
    'geometric': ['horizontal_flip', 'vertical_flip', 'rotate_90', 'rotate_180',
                  'rotate_270', 'random_rotation', 'scale', 'translate', 'random_crop'],
    'special': ['patch_mixing', 'elastic_deformation']
};

// Инициализация
document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
    loadAugmentationsList();
});

function initEventListeners() {
    initErrorHandlers();
    document.getElementById('load-dataset').addEventListener('click', loadDataset);
    document.getElementById('preview-btn').addEventListener('click', updatePreview);
    document.getElementById('run-augmentation').addEventListener('click', runAugmentation);
    document.getElementById('modal-cancel').addEventListener('click', closeModal);
    document.getElementById('modal-apply').addEventListener('click', applyModalParams);

    // Кнопки выбора папки
    document.getElementById('browse-dataset').addEventListener('click', () => browseFolder('dataset-path'));
    document.getElementById('browse-output').addEventListener('click', () => browseFolder('output-path'));
}

// Функция выбора папки через серверный API (нативный диалог Windows)
async function browseFolder(inputId) {
    const input = document.getElementById(inputId);

    try {
        // Вызываем серверный API, который откроет нативный диалог Windows
        const response = await fetch(`${API_BASE}/api/browse-folder`);
        const data = await response.json();

        if (data.error) {
            showError('Ошибка: ' + data.error);
            return;
        }

        if (data.path) {
            input.value = data.path;
        }
        // Если cancelled - ничего не делаем
    } catch (error) {
        showError('Ошибка подключения к серверу');
        console.error(error);
    }
}

// Информационное сообщение (не ошибка)
function showInfo(message) {
    const modal = document.getElementById('error-modal');
    const messageElement = document.getElementById('error-message');
    const icon = modal.querySelector('.error-icon');
    const title = modal.querySelector('h3');

    // Меняем стиль на информационный
    icon.textContent = 'ℹ️';
    title.textContent = 'Информация';
    title.style.color = '#00d4ff';
    modal.querySelector('.modal-content').style.borderColor = '#00d4ff';
    modal.querySelector('.modal-content').style.background = '#0e1a2e';

    messageElement.textContent = message;
    messageElement.style.color = '#aaa';
    modal.classList.remove('hidden');

    // Возвращаем стиль ошибки при закрытии
    const resetStyle = () => {
        icon.textContent = '⚠️';
        title.textContent = 'Ошибка';
        title.style.color = '#ff4d4d';
        modal.querySelector('.modal-content').style.borderColor = '#ff4d4d';
        modal.querySelector('.modal-content').style.background = '#2a0e0e';
        messageElement.style.color = '#ff6b6b';
    };

    // Сбрасываем стиль через 5 секунд или при закрытии
    setTimeout(() => {
        modal.classList.add('hidden');
        resetStyle();
    }, 5000);
}

async function loadDataset() {
    const path = document.getElementById('dataset-path').value;
    if (!path) {
        showError('Введите путь к датасету');
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/api/dataset/set`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path })
        });

        const data = await response.json();
        if (data.error) {
            showError('Ошибка: ' + data.error);
            return;
        }

        state.datasetLoaded = true;
        displayDatasetInfo(data.stats);
        await loadClasses();
        document.getElementById('dataset-info').classList.remove('hidden');
    } catch (error) {
        showError('Ошибка подключения к серверу');
        console.error(error);
    }
}

function initErrorHandlers() {
    // Кнопка "Понятно"
    const errorOkBtn = document.getElementById('error-ok');
    if (errorOkBtn) {
        errorOkBtn.addEventListener('click', () => {
            document.getElementById('error-modal').classList.add('hidden');
        });
    }
    
    // Закрытие при клике на фон
    const errorModal = document.getElementById('error-modal');
    if (errorModal) {
        errorModal.addEventListener('click', (e) => {
            if (e.target === errorModal) {
                errorModal.classList.add('hidden');
            }
        });
    }
}

function displayDatasetInfo(stats) {
    const container = document.getElementById('dataset-stats');
    let html = `<p>Всего изображений: <strong>${stats.total_images}</strong></p>`;
    html += `<p>Классов: <strong>${stats.num_classes}</strong></p>`;
    html += '<div class="stats-grid">';

    // Функция для экранирования HTML
    const escapeHtml = (unsafe) => {
        return unsafe
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    };

    for (const [cls, count] of Object.entries(stats.classes)) {
        // Экранируем название класса перед вставкой в HTML
        const safeCls = escapeHtml(cls);
        html += `<div class="stat-item"><span class="label">${safeCls}</span><span class="value">${count}</span></div>`;
    }

    html += '</div>';
    container.innerHTML = html;
}
async function loadClasses() {
    try {
        const response = await fetch(`${API_BASE}/api/classes`);
        const data = await response.json();
        state.classes = data.classes;

        const select = document.getElementById('preview-class');
        select.innerHTML = '';
        data.classes.forEach(cls => {
            const option = document.createElement('option');
            option.value = cls;
            option.textContent = cls;
            select.appendChild(option);
        });
    } catch (error) {
        console.error('Ошибка загрузки классов:', error);
    }
}

async function loadAugmentationsList() {
    // Статический список (можно загрузить с сервера)
    state.availableAugmentations = [
        { key: 'gaussian_noise', name: 'Гауссов шум', params: { mean: 0, std: 25 } },
        { key: 'rayleigh_noise', name: 'Шум Рэлея', params: { scale: 30 } },
        { key: 'exponential_noise', name: 'Эксп. шум', params: { scale: 25 } },
        { key: 'mean_filter', name: 'Усреднение', params: { kernel_size: 3 } },
        { key: 'gaussian_filter', name: 'Фильтр Гаусса', params: { kernel_size: 5, sigma: 1.0 } },
        { key: 'median_filter', name: 'Медиана', params: { kernel_size: 3 } },
        { key: 'histogram_equalization', name: 'Эквализация', params: {} },
        { key: 'statistical_color_correction', name: 'Статкоррекция', params: { target_mean: 128, target_std: 50 } },
        { key: 'yiq_transform', name: 'YIQ', params: { y_factor: 1.0, i_factor: 1.0, q_factor: 1.0, y_offset: 0 } },
        { key: 'grayscale', name: 'Grayscale', params: {} },
        { key: 'binary', name: 'Бинаризация', params: { use_otsu: true } },
        { key: 'sobel', name: 'Собель', params: { output: 'magnitude', blend: 0.5 } },
        { key: 'prewitt', name: 'Превитт', params: { output: 'magnitude', blend: 0.5 } },
        { key: 'unsharp_masking', name: 'Резкость', params: { amount: 1.5, kernel_size: 5, sigma: 1.0 } },
        { key: 'horizontal_flip', name: 'Гориз. отраж.', params: {} },
        { key: 'vertical_flip', name: 'Верт. отраж.', params: {} },
        { key: 'rotate_90', name: 'Поворот 90°', params: {} },
        { key: 'rotate_180', name: 'Поворот 180°', params: {} },
        { key: 'rotate_270', name: 'Поворот 270°', params: {} },
        { key: 'random_rotation', name: 'Случ. поворот', params: { angle_range: [-30, 30] } },
        { key: 'scale', name: 'Масштаб', params: { scale_range: [0.8, 1.2] } },
        { key: 'translate', name: 'Сдвиг', params: { shift_range: [-10, 10] } },
        { key: 'random_crop', name: 'Обрезка', params: { ratio_range: [0.7, 0.95] } },
        { key: 'patch_mixing', name: 'Патчи', params: { alpha: 0.5, mode: 'random', num_patches: 4, checker_size: 16 } },
        { key: 'elastic_deformation', name: 'Эластичн.', params: { alpha: 34, sigma: 4 } }
    ];

    renderAugmentations();
}

function renderAugmentations() {
    for (const [category, keys] of Object.entries(augmentationCategories)) {
        const container = document.getElementById(`${category}-augmentations`);
        if (!container) continue;

        container.innerHTML = '';
        keys.forEach(key => {
            const aug = state.availableAugmentations.find(a => a.key === key);
            if (!aug) return;

            const div = document.createElement('div');
            div.className = 'aug-item';
            div.dataset.key = key;
            div.innerHTML = `
                <input type="checkbox" id="aug-${key}">
                <label for="aug-${key}">${aug.name}</label>
            `;

            const checkbox = div.querySelector('input');
            checkbox.addEventListener('change', () => toggleAugmentation(key, checkbox.checked));

            container.appendChild(div);
        });
    }
}

function toggleAugmentation(key, selected) {
    if (selected) {
        const aug = state.availableAugmentations.find(a => a.key === key);
        if (aug) {
            state.selectedAugmentations.push({
                name: key,
                displayName: aug.name,
                params: { ...aug.params },
                probability: 1.0
            });
        }
    } else {
        state.selectedAugmentations = state.selectedAugmentations.filter(a => a.name !== key);
    }

    updateSelectedList();
    updateAugmentationStyles();
}

function updateSelectedList() {
    const container = document.getElementById('selected-list');
    container.innerHTML = '';

    if (state.selectedAugmentations.length === 0) {
        container.innerHTML = '<p style="color: #666;">Выберите аугментации из списка выше</p>';
        return;
    }

    state.selectedAugmentations.forEach((aug, index) => {
        const tag = document.createElement('span');
        tag.className = 'selected-tag';
        tag.innerHTML = `
            ${aug.displayName}
            <span class="settings" title="Настроить" data-index="${index}">⚙</span>
            <span class="remove" title="Удалить" data-index="${index}">×</span>
        `;

        tag.querySelector('.remove').addEventListener('click', (e) => {
            removeAugmentation(parseInt(e.target.dataset.index));
        });

        tag.querySelector('.settings').addEventListener('click', (e) => {
            openParamsModal(parseInt(e.target.dataset.index));
        });

        container.appendChild(tag);
    });
}

function updateAugmentationStyles() {
    document.querySelectorAll('.aug-item').forEach(item => {
        const key = item.dataset.key;
        const isSelected = state.selectedAugmentations.some(a => a.name === key);
        item.classList.toggle('selected', isSelected);
        item.querySelector('input').checked = isSelected;
    });
}

function removeAugmentation(index) {
    const aug = state.selectedAugmentations[index];
    state.selectedAugmentations.splice(index, 1);
    updateSelectedList();
    updateAugmentationStyles();
}

function openParamsModal(index) {
    const aug = state.selectedAugmentations[index];
    const modal = document.getElementById('params-modal');
    const title = document.getElementById('modal-title');
    const paramsContainer = document.getElementById('modal-params');

    title.textContent = `Параметры: ${aug.displayName}`;
    paramsContainer.innerHTML = '';

    // Для patch_mixing: определяем какие поля показывать в зависимости от mode
    const isPatchMixing = aug.name === 'patch_mixing';
    const currentMode = aug.params.mode || 'random';

    // Генерация полей параметров
    for (const [key, value] of Object.entries(aug.params)) {
        const div = document.createElement('div');
        div.className = 'form-group';
        div.id = `param-group-${key}`;

        // Для patch_mixing скрываем неактуальные поля
        if (isPatchMixing) {
            if (key === 'num_patches' && currentMode === 'checkerboard') {
                div.style.display = 'none';
            }
            if (key === 'checker_size' && currentMode === 'random') {
                div.style.display = 'none';
            }
        }

        if (typeof value === 'boolean') {
            div.innerHTML = `
                <label>
                    <input type="checkbox" id="param-${key}" ${value ? 'checked' : ''}>
                    ${key}
                </label>
            `;
        } else if (Array.isArray(value)) {
            div.innerHTML = `
                <label>${key}:</label>
                <input type="text" id="param-${key}" value="${JSON.stringify(value)}">
            `;
        } else {
            div.innerHTML = `
                <label>${key}:</label>
                <input type="${typeof value === 'number' ? 'number' : 'text'}"
                       id="param-${key}" value="${value}" step="any">
            `;
        }

        paramsContainer.appendChild(div);
    }

    // Для patch_mixing добавляем обработчик изменения режима
    if (isPatchMixing) {
        const modeInput = document.getElementById('param-mode');
        if (modeInput) {
            modeInput.addEventListener('change', () => {
                const mode = modeInput.value;
                const numPatchesGroup = document.getElementById('param-group-num_patches');
                const checkerSizeGroup = document.getElementById('param-group-checker_size');
                if (numPatchesGroup) {
                    numPatchesGroup.style.display = mode === 'random' ? 'block' : 'none';
                }
                if (checkerSizeGroup) {
                    checkerSizeGroup.style.display = mode === 'checkerboard' ? 'block' : 'none';
                }
            });
        }
    }

    // Добавляем probability
    const probDiv = document.createElement('div');
    probDiv.className = 'form-group';
    probDiv.innerHTML = `
        <label>Вероятность (0-1):</label>
        <input type="number" id="param-probability" value="${aug.probability}" min="0" max="1" step="0.1">
    `;
    paramsContainer.appendChild(probDiv);

    modal.dataset.index = index;
    modal.classList.remove('hidden');
}

function closeModal() {
    document.getElementById('params-modal').classList.add('hidden');
}

function applyModalParams() {
    const modal = document.getElementById('params-modal');
    const index = parseInt(modal.dataset.index);
    const aug = state.selectedAugmentations[index];

    // Сохраняем параметры
    for (const key of Object.keys(aug.params)) {
        const input = document.getElementById(`param-${key}`);
        if (!input) continue;

        if (input.type === 'checkbox') {
            aug.params[key] = input.checked;
        } else if (input.type === 'number') {
            aug.params[key] = parseFloat(input.value);
        } else {
            try {
                aug.params[key] = JSON.parse(input.value);
            } catch {
                aug.params[key] = input.value;
            }
        }
    }

    const probInput = document.getElementById('param-probability');
    if (probInput) {
        aug.probability = parseFloat(probInput.value);
    }

    closeModal();
    updateSelectedList();
}

async function updatePreview() {
    if (!state.datasetLoaded) {
        showError('Сначала загрузите датасет');
        return;
    }

    const className = document.getElementById('preview-class').value;

    try {
        const response = await fetch(`${API_BASE}/api/augmentations/preview`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                class: className,
                augmentations: state.selectedAugmentations.map(a => ({
                    name: a.name,
                    params: a.params,
                    probability: a.probability
                }))
            })
        });

        const data = await response.json();
        if (data.error) {
            showError('Ошибка: ' + data.error);
            return;
        }

        document.getElementById('original-img').src = 'data:image/jpeg;base64,' + data.original;
        document.getElementById('augmented-img').src = 'data:image/jpeg;base64,' + data.augmented;
    } catch (error) {
        showError('Ошибка обновления предпросмотра');
        console.error(error);
    }
}

async function runAugmentation() {
    if (!state.datasetLoaded) {
        showError('Сначала загрузите датасет');
        return;
    }

    const outputPath = document.getElementById('output-path').value;
    if (!outputPath) {
        showError('Укажите путь для сохранения');
        return;
    }

    const trainRatio = parseFloat(document.getElementById('train-ratio').value) / 100;
    const valRatio = parseFloat(document.getElementById('val-ratio').value) / 100;
    const testRatio = parseFloat(document.getElementById('test-ratio').value) / 100;

    if (Math.abs(trainRatio + valRatio + testRatio - 1) > 0.01) {
        showError('Сумма пропорций должна равняться 100%');
        return;
    }

    const applyTo = [];
    if (document.getElementById('apply-train').checked) applyTo.push('train');
    if (document.getElementById('apply-val').checked) applyTo.push('val');
    if (document.getElementById('apply-test').checked) applyTo.push('test');

    const augFactor = parseInt(document.getElementById('aug-factor').value);

    // Показываем прогресс
    document.getElementById('progress-container').classList.remove('hidden');
    document.getElementById('result-container').classList.add('hidden');
    document.getElementById('progress-text').textContent = 'Выполняется аугментация...';
    document.getElementById('progress-fill').style.width = '50%';

    try {
        const response = await fetch(`${API_BASE}/api/augmentations/run`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                output_path: outputPath,
                train_ratio: trainRatio,
                val_ratio: valRatio,
                test_ratio: testRatio,
                augmentation_factor: augFactor,
                apply_to_splits: applyTo,
                augmentations: state.selectedAugmentations.map(a => ({
                    name: a.name,
                    params: a.params,
                    probability: a.probability
                }))
            })
        });

        const data = await response.json();

        document.getElementById('progress-fill').style.width = '100%';

        if (data.error) {
            document.getElementById('progress-text').textContent = 'Ошибка: ' + data.error;
            return;
        }

        document.getElementById('progress-container').classList.add('hidden');
        document.getElementById('result-container').classList.remove('hidden');

        const stats = data.stats;
        document.getElementById('result-stats').innerHTML = `
            <p>Train: <strong>${stats.train}</strong> изображений</p>
            <p>Validation: <strong>${stats.val}</strong> изображений</p>
            <p>Test: <strong>${stats.test}</strong> изображений</p>
            <p>Всего: <strong>${stats.train + stats.val + stats.test}</strong> изображений</p>
            <p style="margin-top: 10px; color: #0f0;">Результат сохранён в: ${outputPath}</p>
        `;
    } catch (error) {
        document.getElementById('progress-text').textContent = 'Ошибка подключения к серверу';
        console.error(error);
    }
}

function showError(message) {
    const modal = document.getElementById('error-modal');
    const messageElement = document.getElementById('error-message');
    
    messageElement.textContent = message;
    modal.classList.remove('hidden');
    
    // Автоматическое закрытие через 10 секунд
    setTimeout(() => {
        modal.classList.add('hidden');
    }, 10000);
}

// Закрытие окна ошибки
document.getElementById('error-ok').addEventListener('click', () => {
    document.getElementById('error-modal').classList.add('hidden');
});

// Закрытие при клике вне окна
document.getElementById('error-modal').addEventListener('click', (e) => {
    if (e.target === document.getElementById('error-modal')) {
        document.getElementById('error-modal').classList.add('hidden');
    }
});