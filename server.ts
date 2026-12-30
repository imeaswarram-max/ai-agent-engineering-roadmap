import dotenv from 'dotenv';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT || 3000);
const MODEL = 'gemini-helium';

app.use(express.json({ limit: '2mb' }));

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Check your Settings > Secrets panel.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function formatApiError(err: unknown): { status: number; message: string } {
  const rawMessage =
    err instanceof Error ? err.message : 'Unexpected server error occurred.';
  if (
    rawMessage.includes('API_KEY_INVALID') ||
    rawMessage.includes('PERMISSION_DENIED') ||
    rawMessage.includes('403')
  ) {
    return {
      status: 403,
      message:
        'Unable to authenticate with the Gemini API. Please verify your API key in the Settings > Secrets panel.',
    };
  }
  if (
    rawMessage.includes('RESOURCE_EXHAUSTED') ||
    rawMessage.includes('429')
  ) {
    return {
      status: 429,
      message:
        'Rate limit or quota reached for the Gemini API. Please wait a moment and try again, or check your billing tier in Settings > Secrets.',
    };
  }
  if (rawMessage.includes('GEMINI_API_KEY is not configured')) {
    return {
      status: 500,
      message: rawMessage,
    };
  }
  return {
    status: 500,
    message: rawMessage,
  };
}

const AGENT_TOOLS = [
  {
    type: 'function' as const,
    name: 'add_subject',
    description:
      'Add a new academic subject or exam course to the student planner.',
    parameters: {
      type: 'object',
      properties: {
        name: {
          type: 'string',
          description: 'Subject name, e.g. Organic Chemistry or Calculus II.',
        },
        examDate: {
          type: 'string',
          description: 'Upcoming exam date in YYYY-MM-DD format.',
        },
        targetHoursPerWeek: {
          type: 'number',
          description: 'Target weekly study hours for this subject (1 to 30).',
        },
        notes: {
          type: 'string',
          description: 'Optional focus notes or syllabus scope.',
        },
      },
      required: ['name', 'examDate', 'targetHoursPerWeek'],
    },
  },
  {
    type: 'function' as const,
    name: 'add_tasks',
    description:
      'Add one or more concrete, prioritized study tasks to the student task board.',
    parameters: {
      type: 'object',
      properties: {
        tasks: {
          type: 'array',
          description: 'List of study tasks to add.',
          items: {
            type: 'object',
            properties: {
              subjectName: {
                type: 'string',
                description:
                  'Name of the subject this task belongs to (matches existing or newly created subject).',
              },
              title: {
                type: 'string',
                description:
                  'Clear action-oriented task title, e.g. "Solve 15 integration-by-parts problems".',
              },
              estimatedMinutes: {
                type: 'number',
                description: 'Estimated time in minutes (15 to 240).',
              },
              dueDate: {
                type: 'string',
                description: 'Due date in YYYY-MM-DD format.',
              },
              priority: {
                type: 'string',
                enum: ['high', 'medium', 'low'],
              },
              difficulty: {
                type: 'string',
                enum: ['easy', 'moderate', 'hard'],
              },
              notes: {
                type: 'string',
                description: 'Optional study technique tip or chapters covered.',
              },
            },
            required: [
              'subjectName',
              'title',
              'estimatedMinutes',
              'dueDate',
              'priority',
              'difficulty',
            ],
          },
        },
      },
      required: ['tasks'],
    },
  },
  {
    type: 'function' as const,
    name: 'add_schedule_blocks',
    description:
      'Schedule focused weekly study time blocks on specific days and start times.',
    parameters: {
      type: 'object',
      properties: {
        blocks: {
          type: 'array',
          description: 'Time blocks to add to the weekly schedule.',
          items: {
            type: 'object',
            properties: {
              subjectName: {
                type: 'string',
                description: 'Subject name for the study block.',
              },
              title: {
                type: 'string',
                description:
                  'Concise session focus, e.g. "Active recall: Chapter 4".',
              },
              dayOfWeek: {
                type: 'number',
                description:
                  'Day index where 0 = Monday, 1 = Tuesday, 2 = Wednesday, 3 = Thursday, 4 = Friday, 5 = Saturday, 6 = Sunday.',
              },
              startTime: {
                type: 'string',
                description: '24-hour start time in HH:MM format, e.g. "16:00".',
              },
              durationMinutes: {
                type: 'number',
                description: 'Session length in minutes (25 to 180).',
              },
            },
            required: [
              'subjectName',
              'title',
              'dayOfWeek',
              'startTime',
              'durationMinutes',
            ],
          },
        },
      },
      required: ['blocks'],
    },
  },
  {
    type: 'function' as const,
    name: 'complete_task',
    description: 'Mark an existing study task as completed by matching its title or ID.',
    parameters: {
      type: 'object',
      properties: {
        taskIdOrTitle: {
          type: 'string',
          description: 'Task ID or exact/partial title to mark as done.',
        },
      },
      required: ['taskIdOrTitle'],
    },
  },
  {
    type: 'function' as const,
    name: 'delete_task',
    description: 'Delete an existing study task by matching its title or ID.',
    parameters: {
      type: 'object',
      properties: {
        taskIdOrTitle: {
          type: 'string',
          description: 'Task ID or exact/partial title to remove.',
        },
      },
      required: ['taskIdOrTitle'],
    },
  },
  {
    type: 'function' as const,
    name: 'clear_schedule',
    description:
      'Clear all existing blocks from the weekly schedule before rebuilding a fresh schedule.',
    parameters: {
      type: 'object',
      properties: {
        reason: {
          type: 'string',
          description: 'Short explanation for clearing the schedule.',
        },
      },
      required: ['reason'],
    },
  },
];

interface IncomingPlannerContext {
  studentName?: string;
  dailyStudyHours?: number;
  preferredStartTime?: string;
  today?: string;
  subjects?: Array<{
    id: string;
    name: string;
    examDate: string;
    targetHoursPerWeek: number;
  }>;
  tasks?: Array<{
    id: string;
    subjectId: string;
    title: string;
    estimatedMinutes: number;
    dueDate: string;
    priority: string;
    status: string;
  }>;
  schedule?: Array<{
    id: string;
    subjectId: string;
    title: string;
    dayOfWeek: number;
    startTime: string;
    durationMinutes: number;
  }>;
}

interface ActionRecord {
  type:
    | 'add_subject'
    | 'add_tasks'
    | 'add_schedule_blocks'
    | 'complete_task'
    | 'delete_task'
    | 'clear_schedule';
  summary: string;
  payload: Record<string, unknown>;
}

function buildSystemInstruction(context: IncomingPlannerContext): string {
  const today = context.today || new Date().toISOString().slice(0, 10);
  const subjects = context.subjects ?? [];
  const tasks = context.tasks ?? [];
  const schedule = context.schedule ?? [];
  const subjectNameById = new Map(subjects.map((s) => [s.id, s.name]));

  const subjectSummary =
    subjects.length > 0
      ? subjects
          .map(
            (s) =>
              `- ${s.name} (exam: ${s.examDate}, target: ${s.targetHoursPerWeek}h/wk)`
          )
          .join('\n')
      : '- None added yet.';

  const taskSummary =
    tasks.length > 0
      ? tasks
          .slice(0, 40)
          .map(
            (t) =>
              `- [${t.status}] "${t.title}" (${subjectNameById.get(t.subjectId) ?? 'General'}, ${t.estimatedMinutes}m, due ${t.dueDate}, ${t.priority} priority, id=${t.id})`
          )
          .join('\n')
      : '- No tasks yet.';

  const dayNames = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  const scheduleSummary =
    schedule.length > 0
      ? schedule
          .slice(0, 40)
          .map(
            (b) =>
              `- ${dayNames[b.dayOfWeek] ?? 'Day'} ${b.startTime} (${b.durationMinutes}m): ${b.title} [${subjectNameById.get(b.subjectId) ?? 'General'}]`
          )
          .join('\n')
      : '- No blocks scheduled yet.';

  return [
    'You are Cadence, a practical, evidence-based AI Study Planning Assistant Agent.',
    'Help the student plan realistically using spaced repetition, active recall, balanced daily cognitive load, and buffer days before exams.',
    'When the user asks you to add subjects, create tasks, build or rebalance a weekly schedule, mark a task complete, or remove a task, USE the provided function tools so the live planner updates immediately.',
    'Only call clear_schedule when the user asks to rebuild, reset, or completely replace their weekly schedule.',
    'Never invent fake grades or pretend to have executed actions without calling the corresponding tool.',
    'Keep responses concise, structured, and immediately actionable (use short bullet points where helpful). Avoid filler or robotic disclaimers.',
    '',
    `Current date: ${today}`,
    `Student: ${context.studentName || 'Student'}`,
    `Daily study capacity: ${context.dailyStudyHours ?? 3} hours/day (preferred start: ${context.preferredStartTime || '16:00'})`,
    '',
    'Current Subjects:',
    subjectSummary,
    '',
    'Current Tasks:',
    taskSummary,
    '',
    'Current Weekly Schedule:',
    scheduleSummary,
  ].join('\n');
}

function summarizeAction(
  name: string,
  args: Record<string, unknown>
): ActionRecord | null {
  switch (name) {
    case 'add_subject': {
      const subjectName = String(args.name ?? 'New Subject').trim();
      return {
        type: 'add_subject',
        summary: `Added subject "${subjectName}"`,
        payload: args,
      };
    }
    case 'add_tasks': {
      const tasks = Array.isArray(args.tasks) ? args.tasks : [];
      if (tasks.length === 0) return null;
      return {
        type: 'add_tasks',
        summary: `Added ${tasks.length} study ${tasks.length === 1 ? 'task' : 'tasks'}`,
        payload: args,
      };
    }
    case 'add_schedule_blocks': {
      const blocks = Array.isArray(args.blocks) ? args.blocks : [];
      if (blocks.length === 0) return null;
      return {
        type: 'add_schedule_blocks',
        summary: `Scheduled ${blocks.length} study ${blocks.length === 1 ? 'block' : 'blocks'}`,
        payload: args,
      };
    }
    case 'complete_task':
      return {
        type: 'complete_task',
        summary: `Marked "${String(args.taskIdOrTitle ?? 'task')}" complete`,
        payload: args,
      };
    case 'delete_task':
      return {
        type: 'delete_task',
        summary: `Removed "${String(args.taskIdOrTitle ?? 'task')}"`,
        payload: args,
      };
    case 'clear_schedule':
      return {
        type: 'clear_schedule',
        summary: 'Cleared existing weekly schedule',
        payload: args,
      };
    default:
      return null;
  }
}

app.post('/api/agent/chat', async (req, res) => {
  try {
    const { message, history, context } = req.body as {
      message?: string;
      history?: Array<{ role: 'user' | 'assistant'; content: string }>;
      context?: IncomingPlannerContext;
    };

    if (!message || typeof message !== 'string' || !message.trim()) {
      res.status(400).json({ error: 'Please enter a message for the study agent.' });
      return;
    }

    const ai = getGeminiClient();
    const systemInstruction = buildSystemInstruction(context ?? {});

    // Compact prior conversation context into a single user turn to stay stateless (store: false)
    const recentHistory = Array.isArray(history) ? history.slice(-6) : [];
    const transcript =
      recentHistory.length > 0
        ? recentHistory
            .map(
              (m) =>
                `${m.role === 'user' ? 'Student' : 'Cadence'}: ${m.content.slice(0, 600)}`
            )
            .join('\n')
        : '';

    const promptText = transcript
      ? `Recent conversation:\n${transcript}\n\nStudent's new request:\n${message.trim()}`
      : message.trim();

    const actions: ActionRecord[] = [];
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let conversationInput: any[] = [
      { type: 'user_input', content: [{ type: 'text', text: promptText }] },
    ];

    let finalReply = '';
    const maxRounds = 3;

    for (let round = 0; round < maxRounds; round++) {
      const interaction = await ai.interactions.create({
        model: MODEL,
        input: conversationInput,
        system_instruction: systemInstruction,
        tools: AGENT_TOOLS,
        store: false,
      });

      const steps = interaction.steps ?? [];
      const functionCalls = steps.filter(
        (step): step is Extract<typeof step, { type: 'function_call' }> =>
          step.type === 'function_call'
      );

      if (functionCalls.length === 0) {
        finalReply = interaction.output_text?.trim() ?? '';
        break;
      }

      const resultSteps = functionCalls.map((call) => {
        const args = (call.arguments ?? {}) as Record<string, unknown>;
        const action = summarizeAction(call.name, args);
        if (action) {
          actions.push(action);
        }
        return {
          type: 'function_result' as const,
          call_id: call.id,
          name: call.name,
          result: JSON.stringify(
            action
              ? { status: 'applied', summary: action.summary }
              : { status: 'ignored', reason: 'Empty or unknown tool call.' }
          ),
        };
      });

      conversationInput = [...conversationInput, ...steps, ...resultSteps];
      if (interaction.output_text?.trim()) {
        finalReply = interaction.output_text.trim();
      }
    }

    if (!finalReply) {
      finalReply =
        actions.length > 0
          ? `Done. ${actions.map((a) => a.summary).join(', ')}. Review the updated Tasks and Schedule tabs.`
          : 'I reviewed your request. Tell me your subjects, exam dates, or daily study hours and I will build a tailored plan.';
    }

    res.json({ reply: finalReply, actions });
  } catch (err) {
    const formatted = formatApiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

app.post('/api/agent/quick-plan', async (req, res) => {
  try {
    const { goal, subjects, examDates, dailyHours, preferredWindow } =
      req.body as {
        goal?: string;
        subjects?: string;
        examDates?: string;
        dailyHours?: number;
        preferredWindow?: string;
      };

    if (!subjects || typeof subjects !== 'string' || !subjects.trim()) {
      res.status(400).json({ error: 'Please list at least one subject to plan.' });
      return;
    }

    const ai = getGeminiClient();
    const today = new Date().toISOString().slice(0, 10);

    const prompt = [
      `Today is ${today}.`,
      `Build a practical 1-week study plan for this student:`,
      `Goal: ${goal?.trim() || 'Prepare steadily for upcoming exams'}`,
      `Subjects: ${subjects.trim()}`,
      `Exam dates / deadlines: ${examDates?.trim() || 'Within the next 3-4 weeks'}`,
      `Available study hours per day: ${Number(dailyHours) || 3}`,
      `Preferred study window: ${preferredWindow || 'mixed'}`,
      '',
      'Generate:',
      '- subjects with realistic YYYY-MM-DD exam dates and weekly target hours',
      '- 6 to 10 concrete, active-recall tasks distributed across the subjects',
      '- 8 to 14 balanced weekly study schedule blocks (dayOfWeek 0=Mon..6=Sun, HH:MM startTime, durationMinutes 45-90)',
      '- a brief 2-sentence strategy summary',
    ].join('\n');

    const interaction = await ai.interactions.create({
      model: MODEL,
      input: prompt,
      system_instruction:
        'You are an expert study planning agent. Output strictly valid JSON matching the schema.',
      store: false,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            strategySummary: { type: 'string' },
            subjects: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  name: { type: 'string' },
                  examDate: { type: 'string' },
                  targetHoursPerWeek: { type: 'number' },
                  notes: { type: 'string' },
                },
                required: ['name', 'examDate', 'targetHoursPerWeek'],
              },
            },
            tasks: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  subjectName: { type: 'string' },
                  title: { type: 'string' },
                  estimatedMinutes: { type: 'number' },
                  dueDate: { type: 'string' },
                  priority: { type: 'string', enum: ['high', 'medium', 'low'] },
                  difficulty: {
                    type: 'string',
                    enum: ['easy', 'moderate', 'hard'],
                  },
                  notes: { type: 'string' },
                },
                required: [
                  'subjectName',
                  'title',
                  'estimatedMinutes',
                  'dueDate',
                  'priority',
                  'difficulty',
                ],
              },
            },
            schedule: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  subjectName: { type: 'string' },
                  title: { type: 'string' },
                  dayOfWeek: { type: 'number' },
                  startTime: { type: 'string' },
                  durationMinutes: { type: 'number' },
                },
                required: [
                  'subjectName',
                  'title',
                  'dayOfWeek',
                  'startTime',
                  'durationMinutes',
                ],
              },
            },
          },
          required: ['strategySummary', 'subjects', 'tasks', 'schedule'],
        },
      },
    });

    const jsonText = interaction.output_text?.trim();
    if (!jsonText) {
      res.status(502).json({ error: 'The agent returned an empty plan. Please try again.' });
      return;
    }

    const plan = JSON.parse(jsonText);
    res.json({ plan });
  } catch (err) {
    const formatted = formatApiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Cadence Study Planner server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
