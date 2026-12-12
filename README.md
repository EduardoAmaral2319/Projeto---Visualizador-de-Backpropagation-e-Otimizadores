# Play - IA! — Visualizador Interativo de Backpropagation e Otimizadores

![Interface do Play - IA!](Interface%20do%20Play%20-%20IA!.png)

link do projeto rodando diretamente no navegador sem
servidor local: https://eduardoamaral2319.github.io/Projeto---Visualizador-de-Backpropagation-e-Otimizadores/

**Fundação Universidade Federal de Rondônia (UNIR)**  
Departamento Acadêmico de Ciência da Computação (DACC)  
Disciplina: Cálculo III (DIN00018) — Semestre 2026.2  
Docente: Prof. Esp. Rodrigo Duarte de Oliveira Tolêdo  
Ação de Extensão: Aplicação do Cálculo como Ferramenta Computacional

## 1. Descrição do projeto

O **Play - IA!** é uma aplicação web interativa que integra um jogo de plataforma 2D a uma rede neural artificial capaz de aprender a partir das ações de um jogador humano, por meio de aprendizado supervisionado por imitação (*behavioral cloning*).

O projeto tem como objetivo demonstrar a aplicação prática dos conteúdos de Cálculo I, II e III no treinamento de redes neurais. A ferramenta permite acompanhar a propagação direta, a retropropagação do erro, a matriz Jacobiana da função Softmax e o comportamento dos otimizadores SGD e Adam durante o treinamento.

As operações matriciais, as funções de ativação, os algoritmos de otimização e a verificação numérica dos gradientes foram implementados em JavaScript, sem bibliotecas externas de aprendizado de máquina ou computação numérica.

A aplicação foi desenvolvida como recurso didático para estudantes de graduação, alunos de cursos técnicos e desenvolvedores interessados em compreender os fundamentos matemáticos da inteligência artificial.

## 2. Tecnologias utilizadas

- **HTML5:** estrutura da aplicação.
- **CSS3:** estilização e organização da interface com CSS Grid.
- **JavaScript (ES6 Modules):** lógica do jogo, operações matemáticas e treinamento da rede neural.
- **HTML5 Canvas 2D:** renderização do jogo, da rede neural e das visualizações.
- **JSON:** exportação e importação dos conjuntos de dados de treinamento.

## 3. Instalação e execução

### Pré-requisitos

- Git, para clonar o repositório;
- Python 3 **ou** Node.js com npm, para iniciar um servidor HTTP local;
- Navegador web atualizado.

A aplicação não exige a instalação de bibliotecas de aprendizado de máquina nem a compilação do código JavaScript. O servidor HTTP local é necessário para o carregamento dos módulos ES6; abrir o arquivo `index.html` diretamente pelo protocolo `file://` não é o procedimento recomendado.

### Passo a passo

**1. Clone o repositório:**

```bash
git clone https://github.com/EduardoAmaral2319/Projeto---Visualizador-de-Backpropagation-e-Otimizadores.git
```

**2. Acesse a pasta do projeto:**

```bash
cd Projeto---Visualizador-de-Backpropagation-e-Otimizadores
```

**3. Inicie o servidor HTTP local utilizando uma das opções abaixo.**

Com Python 3:

```bash
python -m http.server 8000
```

Caso o comando `python` não esteja disponível, tente `python3 -m http.server 8000` ou, no Windows, `py -m http.server 8000`.

Alternativamente, com Node.js e npm instalados:

```bash
npx serve .
```

O comando `npx` pode solicitar a instalação do pacote `serve` na primeira execução.

**4. Abra a aplicação no navegador.**

Com o servidor Python, acesse [http://localhost:8000](http://localhost:8000). Com `npx serve .`, utilize o endereço exibido no terminal.

Para encerrar o servidor, pressione `Ctrl+C` no terminal. Caso alterações no código não apareçam no navegador, utilize `Ctrl+Shift+R` para recarregar a página sem cache.

## 4. Como utilizar a aplicação

1. **Gravar Ações:** controle o jogador na fase Especialista. Utilize `Espaço` para pular e as setas `←` e `→` para se movimentar. Procure registrar exemplos das quatro classes de ação, observando os respectivos contadores de amostras.
2. **Exportar dataset:** salve as ações coletadas em um arquivo JSON para reutilizá-las em experimentos posteriores. Caso já possua um conjunto de dados, utilize **Importar dataset**.
3. **Ativação:** selecione Sigmoid ou ReLU para a camada oculta. Ao alternar a ativação, as redes são reinicializadas e o dataset é mantido.
4. **Treinar IA:** transfira o controle do agente para a rede neural. SGD e Adam são treinados em paralelo, a partir dos mesmos parâmetros iniciais e utilizando os mesmos mini-batches dentro de cada configuração de ativação.
5. **Otimizador:** escolha a rede que será exibida nos painéis e controlará o agente.
6. **Painel:** alterne entre a matriz Jacobiana e as equações matemáticas com os valores calculados durante a execução.
7. **Verificar Gradiente:** execute o *Gradient Check* para comparar os gradientes analíticos do backpropagation com aproximações numéricas por diferenças finitas centrais.
8. Acompanhe as curvas de perda suavizada de SGD e Adam no painel de convergência.

## 5. Arquitetura da rede neural

A rede possui topologia **[4, 6, 4]**, com 58 parâmetros treináveis.

| Camada | Características |
|---|---|
| Entrada | Quatro variáveis normalizadas: posição vertical, velocidade vertical, posição horizontal e distância ao obstáculo mais próximo. |
| Oculta | Seis neurônios, com função de ativação Sigmoid ou ReLU. |
| Saída | Quatro probabilidades calculadas pela função Softmax. |

As quatro ações possíveis são `jump` (pular), `left` (esquerda), `right` (direita) e `none` (nenhuma ação).

A função de perda utilizada é a entropia cruzada categórica. O treinamento ajusta os pesos e vieses da rede com o objetivo de reduzir essa perda nos dados registrados pelo especialista.

## 6. Fundamentação matemática e conexão com Cálculo

| Conteúdo | Aplicação no software | Arquivos relacionados |
|---|---|---|
| Derivadas ordinárias e taxas de variação | Relação entre posição, velocidade e aceleração do agente. | `src/game/engine.js`, `src/game/player.js` |
| Integração numérica | Atualização da posição e da velocidade pelo método de Euler semi-implícito. | `src/game/` |
| Continuidade e diferenciabilidade | Funções de ativação Sigmoid e ReLU e suas derivadas. | `src/math/activations.js` |
| Séries de Taylor | Aproximação de derivadas por diferenças finitas centrais. | `src/math/gradcheck.js` |
| Séries geométricas | Médias móveis exponenciais e correção de viés no Adam. | `src/math/optimizers.js` |
| Funções multivariáveis e derivadas parciais | Função de perda e cálculo dos gradientes dos parâmetros. | `src/math/nn.js` |
| Matriz Jacobiana | Derivadas das probabilidades da Softmax em relação aos logits. | `src/math/activations.js` |
| Regra da cadeia multivariável | Retropropagação do erro pelas camadas da rede. | `src/math/nn.js`, `src/ui/visualizer.js` |
| Gradiente e otimização | Atualização dos parâmetros pelos algoritmos SGD e Adam. | `src/math/optimizers.js` |
| Visualização matemática | Curvas de perda, diagrama da rede e equações com valores reais. | `src/ui/charts.js`, `src/ui/visualizer.js`, `src/main.js` |

### Equações principais

- **Sigmoid:** σ(z) = 1/(1 + exp(−z)); sua derivada é σ(z)(1 − σ(z)).
- **ReLU:** f(z) = max(0, z); sua derivada é 1 para z > 0 e 0 para z < 0. A derivada clássica não existe em z = 0, ponto no qual o código adota convencionalmente o valor zero.
- **Jacobiana da Softmax:** Jᵢⱼ = ŷᵢ(δᵢⱼ − ŷⱼ), em que δᵢⱼ representa o delta de Kronecker.
- **SGD:** atualização dos parâmetros na direção oposta ao gradiente médio do mini-batch.
- **Adam:** atualização adaptativa dos parâmetros com estimativas corrigidas do primeiro e do segundo momentos do gradiente.

As formulações completas e suas demonstrações estão descritas no relatório técnico-extensionista do projeto.

## 7. Validação matemática e resultados experimentais

### Gradient Check

A rotina de verificação numérica compara os gradientes analíticos obtidos pelo backpropagation com aproximações por diferenças finitas centrais, utilizando um passo h = 10⁻⁵. O teste percorre os 58 parâmetros treináveis da rede e registra o maior erro relativo estabilizado. O critério de aprovação é Emax < 10⁻⁵.

A aprovação verifica a consistência dos gradientes nos casos avaliados, não constituindo garantia de correção para todas as entradas nem de convergência do treinamento.

### Resultados

Conforme registrado no relatório técnico-extensionista, os experimentos utilizaram um mesmo dataset de 201 amostras, mini-batches de tamanho 8 e 1.500 atualizações por rede. Dentro de cada função de ativação, SGD e Adam partiram dos mesmos parâmetros iniciais e receberam os mesmos mini-batches.

| Ativação | Otimizador | Taxa de aprendizado | Amostras | Atualizações | Perda final suavizada | Emax |
|---|---|---:|---:|---:|---:|---:|
| Sigmoid | SGD | 0,15 | 201 | 1500 | 0,309 | 3,14 × 10⁻⁷ |
| Sigmoid | Adam | 0,01 | 201 | 1500 | 0,209 | 3,54 × 10⁻⁸ |
| ReLU | SGD | 0,15 | 201 | 1500 | 0,266 | 9,98 × 10⁻⁶ |
| ReLU | Adam | 0,01 | 201 | 1500 | 0,155 | 3,32 × 10⁻⁷ |

Nos cenários avaliados, Adam apresentou uma perda final suavizada aproximadamente 32,36% menor com Sigmoid e 41,73% menor com ReLU, em comparação ao SGD. A configuração ReLU com Adam apresentou a menor perda final suavizada (0,155).

Todos os erros máximos registrados no Gradient Check ficaram abaixo da tolerância de 10⁻⁵, embora ReLU com SGD tenha apresentado resultado próximo desse limite.

A distribuição uniforme de probabilidades entre as quatro ações possui entropia cruzada ln(4) ≈ 1,386. Esse valor é uma referência para as curvas de perda e não representa diretamente a acurácia da rede.

Os resultados são exploratórios e específicos das configurações utilizadas. As taxas de aprendizado dos otimizadores são diferentes, e a perda final não permite, isoladamente, concluir sobre velocidade de convergência, superioridade geral de um algoritmo ou capacidade de generalização.

## 8. Estrutura do projeto

```text
.
├── index.html
├── README.md
├── styles/
│   └── main.css
└── src/
    ├── main.js
    ├── game/
    │   ├── engine.js
    │   ├── player.js
    │   └── telemetry.js
    ├── math/
    │   ├── matrix.js
    │   ├── activations.js
    │   ├── nn.js
    │   ├── optimizers.js
    │   └── gradcheck.js
    └── ui/
        ├── visualizer.js
        └── charts.js
```

- `src/game/`: simulação física, controle do jogador e coleta das ações do especialista.
- `src/math/`: operações matriciais, funções de ativação, rede neural, otimizadores e verificação de gradientes.
- `src/ui/`: visualização da rede neural e curvas de perda.
- `src/main.js`: integração dos módulos, controles da interface e treinamento.

## 9. Limitações e trabalhos futuros

- A arquitetura da rede neural é fixa em [4, 6, 4].
- O agente utiliza apenas quatro variáveis de entrada e depende da qualidade e diversidade das ações registradas pelo especialista.
- A distribuição desigual das classes pode prejudicar o aprendizado de determinadas ações.
- Os obstáculos possuem dimensões e velocidade constantes.
- A capacidade de generalização em estados não vistos durante o treinamento não foi avaliada sistematicamente.

Como melhorias futuras, propõe-se permitir a configuração da arquitetura da rede, variar as características dos obstáculos, realizar experimentos com diferentes sementes aleatórias e conjuntos de teste independentes e investigar algoritmos de aprendizado por reforço.

## 10. Autores

Projeto desenvolvido pelos discentes de Ciência da Computação da Universidade Federal de Rondônia (UNIR):

- Carlos Eduardo Pimentel Amaral
- Rodrigo dos Santos Moço
- Arthur Pires dos Santos
- Pedro Artur Pereira Oliveira Santos
- Guilherme Seidel Quirino
- Luiz Guilherme Gomes Cunha

## 11. Referências bibliográficas

- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. *Deep Learning*. Cambridge: MIT Press, 2016. [Disponível online](https://www.deeplearningbook.org/).
- GUIDORIZZI, H. L. *Um Curso de Cálculo*. Vol. 2 e 3. 5. ed. Rio de Janeiro: LTC, 2002.
- HAIRER, E.; LUBICH, C.; WANNER, G. *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*. 2. ed. Berlin: Springer, 2006.
- HE, K.; ZHANG, X.; REN, S.; SUN, J. Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. In: ICCV, 2015. [DOI](https://doi.org/10.1109/ICCV.2015.123).
- KINGMA, D. P.; BA, J. Adam: A Method for Stochastic Optimization. In: ICLR, 2015. [Disponível online](https://arxiv.org/abs/1412.6980).
- LEITHOLD, L. *O Cálculo com Geometria Analítica*. Vol. 2. 3. ed. São Paulo: Harbra, 1994.
- RUMELHART, D. E.; HINTON, G. E.; WILLIAMS, R. J. Learning representations by back-propagating errors. *Nature*, v. 323, p. 533–536, 1986. [DOI](https://doi.org/10.1038/323533a0).
- STEWART, J. *Cálculo*. Vol. 2. 8. ed. São Paulo: Cengage Learning, 2016.

## 12. Transparência sobre o uso de IA

Parte do código e dos testes de mesa foi desenvolvida com apoio de inteligência artificial (Claude, da Anthropic) e revisada pela equipe, conforme informado na documentação original do projeto.
