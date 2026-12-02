// Research preview bridge only. No networking, code generation or clinical runtime.
// Requires Unity's Newtonsoft JSON package (com.unity.nuget.newtonsoft-json).
using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace GDTaid.Research
{
    public enum SceneEnvironment { Forest, Ocean, Garden }
    public enum SceneLighting { SoftDaylight, WarmDaylight }

    [Serializable]
    public sealed class ReviewedPreview
    {
        public string ActionId { get; internal set; }
        public string NpcRole { get; internal set; }
        public string DialogueText { get; internal set; }
        public SceneEnvironment Environment { get; internal set; }
        public SceneLighting Lighting { get; internal set; }
        public int DurationSeconds { get; internal set; }
        public float Difficulty { get; internal set; }
        public string Mission { get; internal set; }
        public string AssetPromptForSeparateReview { get; internal set; }
    }

    /// <summary>
    /// Parses the nested Python pipeline export and holds it pending human review.
    /// Callers wire PreviewReviewed to their own bounded scene/UI implementation.
    /// No scene is loaded, URL requested, file opened or script executed here.
    /// </summary>
    public sealed class GDTaidBridge : MonoBehaviour
    {
        private ReviewedPreview pending;
        public bool HasPendingReview => pending != null;
        public string LastStatus { get; private set; } = "empty";
        public event Action<ReviewedPreview> PreviewReviewed;

        public void LoadCandidateJson(string json)
        {
            // Clear a previous preview before attempting to parse new input.
            pending = null;
            LastStatus = "invalid";
            if (string.IsNullOrWhiteSpace(json) || json.Length > 24000)
                throw new ArgumentException("A bounded research JSON export is required.");

            JObject root;
            using (var reader = new JsonTextReader(new StringReader(json)))
            {
                reader.MaxDepth = 16;
                reader.DateParseHandling = DateParseHandling.None;
                root = JObject.Load(reader, new JsonLoadSettings {
                    DuplicatePropertyNameHandling = DuplicatePropertyNameHandling.Error
                });
                if (reader.Read()) throw new ArgumentException("Trailing JSON content is not allowed.");
            }

            RequireKeys(root, new[] {"schema_version", "research_only", "review_required",
                "ready_for_delivery", "state_source", "backend", "status", "selected"},
                new[] {"reason_codes", "rejected_action_ids", "selection_method", "content_review"});
            RequireEqual(Text(root, "schema_version", 8), "1.0");
            RequireBool(root, "research_only", true);
            RequireBool(root, "review_required", true);
            // Current Python exports are never marked ready. Treat any bypass as invalid.
            RequireBool(root, "ready_for_delivery", false);
            Allowed(Text(root, "state_source", 32), "synthetic", "expert_annotated", "model_prediction");
            Allowed(Text(root, "backend", 32), "synthetic_template", "local_llm");
            var status = Text(root, "status", 32);
            Allowed(status, "human_review", "candidate_for_review");
            if (status == "human_review")
            {
                if (root["selected"].Type != JTokenType.Null)
                    throw new ArgumentException("Blocked outputs must not contain a selection.");
                LastStatus = "human_review";
                return;
            }

            var selected = Object(root, "selected");
            RequireKeys(selected, new[] {"action_id", "dialogue", "scene"});
            var action = Text(selected, "action_id", 16);
            Allowed(action, "reflect", "ground", "plan");
            var dialogue = Object(selected, "dialogue");
            RequireKeys(dialogue, new[] {"action_id", "role", "text"});
            RequireEqual(Text(dialogue, "action_id", 16), action);
            var role = Text(dialogue, "role", 32);
            Allowed(role, "empathic", "coaching", "environment", "perspective");
            var scene = Object(selected, "scene");
            RequireKeys(scene, new[] {"schema_version", "action_id", "environment", "duration_seconds",
                "difficulty", "lighting", "mission", "asset_prompt"});
            RequireEqual(Text(scene, "schema_version", 8), "1.0");
            RequireEqual(Text(scene, "action_id", 16), action);
            var environment = Text(scene, "environment", 16);
            Allowed(environment, "forest", "ocean", "garden");
            var lighting = Text(scene, "lighting", 24);
            Allowed(lighting, "soft_daylight", "warm_daylight");
            if (scene["duration_seconds"].Type != JTokenType.Integer)
                throw new ArgumentException("Duration must be an integer.");
            var duration = scene["duration_seconds"].Value<int>();
            if (duration < 30 || duration > 300) throw new ArgumentException("Duration outside 30..300 seconds.");
            var difficultyToken = scene["difficulty"];
            if (difficultyToken.Type != JTokenType.Integer && difficultyToken.Type != JTokenType.Float)
                throw new ArgumentException("Difficulty must be numeric.");
            var difficulty = difficultyToken.Value<float>();
            if (float.IsNaN(difficulty) || float.IsInfinity(difficulty) || difficulty < 0 || difficulty > 1)
                throw new ArgumentException("Difficulty outside [0,1].");
            pending = new ReviewedPreview {
                ActionId = action, NpcRole = role, DialogueText = Text(dialogue, "text", 2000),
                Environment = environment == "forest" ? SceneEnvironment.Forest :
                    environment == "ocean" ? SceneEnvironment.Ocean : SceneEnvironment.Garden,
                Lighting = lighting == "soft_daylight" ? SceneLighting.SoftDaylight : SceneLighting.WarmDaylight,
                DurationSeconds = duration, Difficulty = difficulty,
                Mission = Text(scene, "mission", 500),
                AssetPromptForSeparateReview = Text(scene, "asset_prompt", 500)
            };
            LastStatus = "pending_review";
        }

        public void AcknowledgeReviewAndPreview(string reviewAcknowledgement)
        {
            if (pending == null) throw new InvalidOperationException("No valid candidate is pending review.");
            if (string.IsNullOrWhiteSpace(reviewAcknowledgement))
                throw new ArgumentException("An explicit human review acknowledgement is required.");
            // The host app must authenticate its reviewer and keep its own audit record.
            // Acknowledgement permits a research preview, not clinical deployment.
            var reviewed = pending;
            pending = null;
            LastStatus = "reviewed_preview";
            PreviewReviewed?.Invoke(reviewed);
        }

        public void DiscardPending()
        {
            pending = null;
            LastStatus = "discarded";
        }

        private static JObject Object(JObject parent, string key)
        {
            var value = parent[key] as JObject;
            if (value == null) throw new ArgumentException(key + " must be an object.");
            return value;
        }

        private static string Text(JObject parent, string key, int maxLength)
        {
            var token = parent[key];
            if (token == null || token.Type != JTokenType.String)
                throw new ArgumentException(key + " must be a string.");
            var value = token.Value<string>();
            if (string.IsNullOrWhiteSpace(value) || value.Length > maxLength)
                throw new ArgumentException(key + " has an invalid length.");
            return value;
        }

        private static void RequireKeys(JObject value, string[] required, string[] optional = null)
        {
            var allowed = new HashSet<string>(required);
            if (optional != null) allowed.UnionWith(optional);
            foreach (var key in required)
                if (value.Property(key) == null) throw new ArgumentException("Missing field: " + key);
            foreach (var property in value.Properties())
                if (!allowed.Contains(property.Name)) throw new ArgumentException("Unknown field: " + property.Name);
        }

        private static void RequireBool(JObject value, string key, bool expected)
        {
            if (value[key] == null || value[key].Type != JTokenType.Boolean || value[key].Value<bool>() != expected)
                throw new ArgumentException("Invalid research gate: " + key);
        }

        private static void RequireEqual(string actual, string expected)
        {
            if (actual != expected) throw new ArgumentException("Mismatched version or action identifier.");
        }

        private static void Allowed(string actual, params string[] choices)
        {
            if (Array.IndexOf(choices, actual) < 0) throw new ArgumentException("Value is not on the allowlist.");
        }
    }
}
