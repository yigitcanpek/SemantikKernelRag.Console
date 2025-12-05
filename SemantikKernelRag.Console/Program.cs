using System;
using System.Linq;
using System.Collections.Generic;
using System.Threading.Tasks;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.Connectors.Ollama;
using Microsoft.SemanticKernel.Embeddings; // ITextEmbeddingGenerationService
using Microsoft.Extensions.DependencyInjection;

await MainAsync();

static async Task MainAsync()
{
    static float CosineSimilarity(float[] a, float[] b)
    {
        if (a == null || b == null) return 0f;
        if (a.Length != b.Length) return 0f;
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        if (na == 0 || nb == 0) return 0f;
        return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb)));
    }


    var builder = Kernel.CreateBuilder();

    builder.AddOllamaChatCompletion(
        modelId: "deepseek-r1",
        endpoint: new Uri("http://localhost:11434")
    );

    builder.AddOllamaTextEmbeddingGeneration(
        modelId: "nomic-embed-text",
        endpoint: new Uri("http://localhost:11434")
    );

    var kernel = builder.Build();

    var embedService = kernel.Services.GetService<ITextEmbeddingGenerationService>();
    if (embedService == null)
    {
        Console.WriteLine("ITextEmbeddingGenerationService bulunamadı. Paket/versiyon kontrolü yap.");
        return;
    }

    var store = new List<Doc>();

    async Task AddDocumentAsync(string id, string text)
    {
        var inputs = new List<string> { text };
        var embeddings = await embedService.GenerateEmbeddingsAsync(inputs);
        var vec = embeddings[0].ToArray();
        store.Add(new Doc { Id = id, Text = text, Vector = vec });
    }

    await AddDocumentAsync("selcuklu1", "Selçuklu Devleti Orta Asya'dan Anadolu'ya uzanan ticaret yollarını kontrol ederek bölgesel ticareti güçlendirmiştir.");
    await AddDocumentAsync("osmanli1", "Osmanlı Devleti ipek ve baharat yollarında büyük ekonomik güce sahipti.");
    await AddDocumentAsync("mogol1", "Moğolların ticaret yolları üzerindeki etkisi büyük ölçüde yıkıcı olmuştur.");

    Console.WriteLine("📌 Belgeler embed edildi ve in-memory store'a eklendi.\n");

    Console.Write("Soru: ");
    string question = Console.ReadLine()?.Trim();
    if (string.IsNullOrEmpty(question))
    {
        Console.WriteLine("Geçerli bir soru gir.");
        return;
    }

    var qEmbList = await embedService.GenerateEmbeddingsAsync(new List<string> { question });
    var qVec = qEmbList[0].ToArray();

    var scored = store
        .Select(d => new
        {
            Doc = d,
            Score = CosineSimilarity(qVec, d.Vector)
        })
        .OrderByDescending(x => x.Score)
        .Take(3)
        .ToList();

    Console.WriteLine("\nEn yakın parçalar:");
    foreach (var s in scored) Console.WriteLine($"{s.Doc.Id} (score={s.Score:F4}): {s.Doc.Text}");

    var context = string.Join("\n\n", scored.Select(s => s.Doc.Text));
    var prompt = $@"
Aşağıdaki bilgileri kullanarak soruya kısa ve net bir cevap ver.

Context:
{context}

Soru:
{question}

Cevap:
";

    var answer = await kernel.InvokePromptAsync(prompt);
    Console.WriteLine("\n--- Model Cevabı ---\n");
    Console.WriteLine(answer);
}

class Doc
{
    public string Id { get; set; } = "";
    public string Text { get; set; } = "";
    public float[] Vector { get; set; } = Array.Empty<float>();
}

